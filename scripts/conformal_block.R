########################################################################
# conformal_block.R — Block Conformal Prediction for Coverage Fix
#
# Problem: Standard split conformal gives 93.6% coverage at alpha=0.05
#          (nominal 95%) due to serial dependence in time series.
#
# Solution: Block-calibrated conformal prediction:
#   - Divide calibration data into non-overlapping blocks (size b)
#   - Use block maxima as nonconformity scores
#   - This accounts for within-block dependence
#   - Should achieve >= 95% coverage
#
# Also tests: adjusted alpha method (simple recalibration)
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

cat("================================================================\n")
cat("BLOCK CONFORMAL PREDICTION\n")
cat("================================================================\n\n")

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
TRAIN_WIN    <- 504
REFIT_EVERY  <- 126
CALIB_FRAC   <- 0.2
BLOCK_SIZES  <- c(5, 10, 21)            # trading week, 2 weeks, month
ALPHAS       <- c(0.03, 0.05, 0.10)     # nominal levels

# =====================================================================
# 2. LOAD DATA
# =====================================================================
dt <- load_and_prepare_data()
n_total <- nrow(dt)
refit_points <- seq(TRAIN_WIN, n_total - 1, by = REFIT_EVERY)

cat("Data:", n_total, "obs,", length(refit_points), "refit points\n\n")

xgb_params <- default_xgb_params()

# =====================================================================
# 3. WALK-FORWARD WITH BLOCK CONFORMAL
# =====================================================================
all_results <- data.frame()

for (com in COMMS) {
  cat("========================================\n")
  cat("COMMODITY:", com, "\n")
  cat("========================================\n")

  ret <- dt[[paste0("ret_", com)]]
  brk <- dt[[paste0("break_", com)]]
  roll_vol <- rollapply(ret, ROLLING_WINDOW, sd, fill = NA, align = "right")

  for (variant in c("XGB-Base", "RA-XGB-Full")) {
    cat(sprintf("  Variant: %s\n", variant))

    # Per-day storage for each method
    pred_all <- rep(NA_real_, n_total)

    # Conformal thresholds: standard + block + adjusted
    thresh_standard <- list()
    thresh_block    <- list()
    thresh_adjusted <- list()

    for (a in ALPHAS) {
      a_str <- as.character(a)
      thresh_standard[[a_str]] <- rep(NA_real_, n_total)
      for (bs in BLOCK_SIZES) {
        thresh_block[[paste0(a_str, "_b", bs)]] <- rep(NA_real_, n_total)
      }
      # Adjusted: use alpha_adj = alpha * 0.7 to compensate for dependence
      a_adj <- a * 0.7
      thresh_adjusted[[a_str]] <- rep(NA_real_, n_total)
    }

    for (ri in seq_along(refit_points)) {
      fp <- refit_points[ri]
      full_train_start <- max(1, fp - TRAIN_WIN + 1)
      full_train_end   <- fp
      test_start <- fp + 1
      test_end   <- min(fp + REFIT_EVERY, n_total)

      if (test_start > n_total) break

      n_full_train <- full_train_end - full_train_start + 1
      n_calib <- max(30, floor(n_full_train * CALIB_FRAC))
      n_train_proper <- n_full_train - n_calib

      if (n_train_proper < 100) next

      train_proper_start <- full_train_start
      train_proper_end   <- full_train_start + n_train_proper - 1
      calib_start <- train_proper_end + 1
      calib_end   <- full_train_end

      # Fit RS models
      full_window <- full_train_start:min(test_end, n_total)
      full_ret <- ret[full_window]
      tp_len <- n_train_proper

      probs_hmm  <- fit_hmm_probs(full_ret)
      probs_msar <- fit_msar_probs(full_ret)
      vol_msg    <- fit_msgarch_vol(full_ret)

      # Proper training
      tp_ret <- ret[train_proper_start:train_proper_end]
      lag_tp <- build_lag_matrix(tp_ret)
      y_tp <- tp_ret
      rv_tp <- roll_vol[train_proper_start:train_proper_end]

      X_tp <- if (variant == "RA-XGB-Full") {
        cbind(lag_tp,
              P_HMM = probs_hmm[1:tp_len],
              P_MSAR = probs_msar[1:tp_len],
              Vol_MSG = vol_msg[1:tp_len],
              RVol = rv_tp)
      } else {
        lag_tp
      }

      valid <- complete.cases(X_tp, y_tp)
      if (sum(valid) < 100) next

      d_tp <- xgb.DMatrix(data = X_tp[valid, , drop = FALSE],
                           label = y_tp[valid])
      model <- tryCatch(
        xgb.train(xgb_params, d_tp, nrounds = 200, verbose = 0),
        error = function(e) NULL)
      if (is.null(model)) next

      fallback <- mean(tp_ret, na.rm = TRUE)

      # Compute calibration scores
      calib_scores <- numeric(0)
      n_calib_actual <- calib_end - calib_start + 1

      for (ci in calib_start:calib_end) {
        ci_rel <- ci - full_train_start + 1  # relative index

        test_lags <- numeric(N_LAGS)
        for (l in 1:N_LAGS) {
          if ((ci - l) >= 1) test_lags[l] <- ret[ci - l]
        }

        feat <- if (variant == "RA-XGB-Full") {
          c(test_lags,
            ifelse(is.na(probs_hmm[ci_rel]), 0.5, probs_hmm[ci_rel]),
            ifelse(is.na(probs_msar[ci_rel]), 0.5, probs_msar[ci_rel]),
            ifelse(is.na(vol_msg[ci_rel]), sd(tp_ret, na.rm = TRUE), vol_msg[ci_rel]),
            ifelse(is.na(roll_vol[ci]), sd(tp_ret, na.rm = TRUE), roll_vol[ci]))
        } else {
          test_lags
        }

        pred_ci <- tryCatch(
          predict(model, matrix(feat, nrow = 1)),
          error = function(e) fallback)
        calib_scores <- c(calib_scores, abs(ret[ci] - pred_ci))
      }

      if (length(calib_scores) < 10) next

      # Standard conformal quantiles
      n_cal <- length(calib_scores)
      for (a in ALPHAS) {
        a_str <- as.character(a)
        q_level <- min(ceiling((n_cal + 1) * (1 - a)) / n_cal, 1.0)
        q_std <- quantile(calib_scores, probs = q_level, na.rm = TRUE)

        # Block conformal quantiles
        for (bs in BLOCK_SIZES) {
          n_blocks <- floor(n_cal / bs)
          if (n_blocks < 5) next

          block_maxima <- numeric(n_blocks)
          for (bi in 1:n_blocks) {
            idx <- ((bi - 1) * bs + 1):(bi * bs)
            block_maxima[bi] <- max(calib_scores[idx])
          }

          q_bl_level <- min(ceiling((n_blocks + 1) * (1 - a)) / n_blocks, 1.0)
          q_block <- quantile(block_maxima, probs = q_bl_level, na.rm = TRUE)

          for (j in test_start:test_end) {
            thresh_block[[paste0(a_str, "_b", bs)]][j] <- q_block
          }
        }

        # Adjusted alpha
        a_adj <- a * 0.7
        q_adj_level <- min(ceiling((n_cal + 1) * (1 - a_adj)) / n_cal, 1.0)
        q_adj <- quantile(calib_scores, probs = q_adj_level, na.rm = TRUE)

        for (j in test_start:test_end) {
          thresh_standard[[a_str]][j] <- q_std
          thresh_adjusted[[a_str]][j] <- q_adj
        }
      }

      # Test predictions
      n_test <- test_end - test_start + 1
      for (j in 1:n_test) {
        t_abs <- test_start + j - 1
        t_rel <- t_abs - full_train_start + 1

        test_lags <- numeric(N_LAGS)
        for (l in 1:N_LAGS) {
          if ((t_abs - l) >= 1) test_lags[l] <- ret[t_abs - l]
        }

        feat <- if (variant == "RA-XGB-Full") {
          c(test_lags,
            ifelse(is.na(probs_hmm[t_rel]), 0.5, probs_hmm[t_rel]),
            ifelse(is.na(probs_msar[t_rel]), 0.5, probs_msar[t_rel]),
            ifelse(is.na(vol_msg[t_rel]), sd(tp_ret, na.rm = TRUE), vol_msg[t_rel]),
            ifelse(is.na(roll_vol[t_abs]), sd(tp_ret, na.rm = TRUE), roll_vol[t_abs]))
        } else {
          test_lags
        }

        pred_all[t_abs] <- tryCatch(
          predict(model, matrix(feat, nrow = 1)),
          error = function(e) fallback)
      }
    }

    # Evaluate all methods
    test_idx <- which(!is.na(pred_all) & !is.na(ret))
    act <- ret[test_idx]
    prd <- pred_all[test_idx]
    brk_t <- brk[test_idx]
    resid_abs <- abs(act - prd)
    rmse_val <- sqrt(mean((act - prd)^2))

    # Fixed threshold (baseline)
    rv_test <- roll_vol[test_idx]
    for (kp in c(2.5)) {
      pb <- resid_abs > kp * rv_test; pb[is.na(pb)] <- FALSE
      ev <- evaluate_breaks(pb, brk_t)
      in_int <- resid_abs <= kp * rv_test
      cov <- mean(in_int[!is.na(rv_test)])
      all_results <- rbind(all_results, data.frame(
        Commodity = com, Variant = variant, Method = "Fixed (k=2.5)",
        Alpha = NA, BlockSize = NA,
        RMSE = round(rmse_val, 6), Precision = round(ev$prec, 3),
        Recall = round(ev$rec, 3), F1 = round(ev$f1, 3),
        Lead = round(ev$lead, 1), Coverage = round(cov, 3),
        stringsAsFactors = FALSE))
    }

    # Standard, Block, and Adjusted conformal
    for (a in ALPHAS) {
      a_str <- as.character(a)

      # Standard
      t_std <- thresh_standard[[a_str]][test_idx]
      v_std <- !is.na(t_std)
      if (sum(v_std) > 100) {
        pb <- resid_abs > t_std; pb[is.na(pb)] <- FALSE
        ev <- evaluate_breaks(pb[v_std], brk_t[v_std])
        cov <- mean(resid_abs[v_std] <= t_std[v_std])
        all_results <- rbind(all_results, data.frame(
          Commodity = com, Variant = variant,
          Method = "Standard Conformal", Alpha = a, BlockSize = NA,
          RMSE = round(rmse_val, 6), Precision = round(ev$prec, 3),
          Recall = round(ev$rec, 3), F1 = round(ev$f1, 3),
          Lead = round(ev$lead, 1), Coverage = round(cov, 3),
          stringsAsFactors = FALSE))
      }

      # Block conformal
      for (bs in BLOCK_SIZES) {
        key <- paste0(a_str, "_b", bs)
        t_blk <- thresh_block[[key]][test_idx]
        v_blk <- !is.na(t_blk)
        if (sum(v_blk) > 100) {
          pb <- resid_abs > t_blk; pb[is.na(pb)] <- FALSE
          ev <- evaluate_breaks(pb[v_blk], brk_t[v_blk])
          cov <- mean(resid_abs[v_blk] <= t_blk[v_blk])
          all_results <- rbind(all_results, data.frame(
            Commodity = com, Variant = variant,
            Method = sprintf("Block Conformal (b=%d)", bs),
            Alpha = a, BlockSize = bs,
            RMSE = round(rmse_val, 6), Precision = round(ev$prec, 3),
            Recall = round(ev$rec, 3), F1 = round(ev$f1, 3),
            Lead = round(ev$lead, 1), Coverage = round(cov, 3),
            stringsAsFactors = FALSE))
        }
      }

      # Adjusted alpha
      t_adj <- thresh_adjusted[[a_str]][test_idx]
      v_adj <- !is.na(t_adj)
      if (sum(v_adj) > 100) {
        pb <- resid_abs > t_adj; pb[is.na(pb)] <- FALSE
        ev <- evaluate_breaks(pb[v_adj], brk_t[v_adj])
        cov <- mean(resid_abs[v_adj] <= t_adj[v_adj])
        all_results <- rbind(all_results, data.frame(
          Commodity = com, Variant = variant,
          Method = sprintf("Adjusted Conformal (a_adj=%.3f)", a * 0.7),
          Alpha = a, BlockSize = NA,
          RMSE = round(rmse_val, 6), Precision = round(ev$prec, 3),
          Recall = round(ev$rec, 3), F1 = round(ev$f1, 3),
          Lead = round(ev$lead, 1), Coverage = round(cov, 3),
          stringsAsFactors = FALSE))
      }
    }
  }
}

# =====================================================================
# 4. SUMMARY
# =====================================================================
cat("\n================================================================\n")
cat("COVERAGE COMPARISON\n")
cat("================================================================\n\n")

summary_cov <- all_results %>%
  filter(!is.na(Alpha), Alpha == 0.05) %>%
  group_by(Variant, Method) %>%
  summarise(
    Avg_Coverage = round(mean(Coverage, na.rm = TRUE), 3),
    Avg_F1 = round(mean(F1), 3),
    Avg_Precision = round(mean(Precision), 3),
    Avg_Recall = round(mean(Recall), 3),
    Avg_Lead = round(mean(Lead, na.rm = TRUE), 1),
    .groups = "drop"
  ) %>%
  arrange(Variant, desc(Avg_Coverage))

cat("At nominal alpha=0.05 (target coverage >= 95%):\n\n")
print(summary_cov, n = 30)

# Methods achieving >= 95% coverage
cat("\nMethods achieving >= 95% coverage:\n")
good_cov <- summary_cov %>% filter(Avg_Coverage >= 0.950)
if (nrow(good_cov) > 0) {
  print(good_cov)
} else {
  cat("None achieved 95% exactly. Closest:\n")
  print(summary_cov %>% arrange(desc(Avg_Coverage)) %>% head(5))
}

# =====================================================================
# 5. SAVE
# =====================================================================
write.csv(all_results,
          file.path(OUTPUT_DIR, "table_conformal_block_results.csv"),
          row.names = FALSE)

write.csv(summary_cov,
          file.path(OUTPUT_DIR, "table_conformal_block_summary.csv"),
          row.names = FALSE)

# Full summary across all alphas
full_summary <- all_results %>%
  filter(!is.na(Alpha)) %>%
  group_by(Variant, Method, Alpha) %>%
  summarise(
    Avg_Coverage = round(mean(Coverage, na.rm = TRUE), 3),
    Avg_F1 = round(mean(F1), 3),
    Avg_Lead = round(mean(Lead, na.rm = TRUE), 1),
    .groups = "drop") %>%
  arrange(Variant, Alpha, desc(Avg_Coverage))

write.csv(full_summary,
          file.path(OUTPUT_DIR, "table_conformal_block_full.csv"),
          row.names = FALSE)

cat("\nResults saved.\n")
cat("Done.\n")
