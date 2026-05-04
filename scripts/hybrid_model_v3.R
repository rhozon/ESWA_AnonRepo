########################################################################
# hybrid_model_v3.R — Alternative Break Detection Mechanisms
#
# Extends v2 with three new detection strategies that address the
# accuracy-sensitivity tradeoff:
#
#   A. Regime-Probability Detection — P(high-vol) > tau
#   B. Binary XGBoost Classifier   — separate binary model
#   C. Adaptive Threshold           — kappa * sigma_t * (RMSE_base/RMSE_model)
#
# Also re-evaluates the original Residual method for comparison.
#
# Sources utils.R for shared functions.
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 0) {
  COMMS <- strsplit(args[1], ",")[[1]]
  cat("CLI override — running for:", paste(COMMS, collapse = ", "), "\n")
}

cat("================================================================\n")
cat("HYBRID MODEL v3 — ALTERNATIVE DETECTION MECHANISMS\n")
cat("================================================================\n\n")

# =====================================================================
# 1. LOAD DATA
# =====================================================================
dt <- load_and_prepare_data()
n_total <- nrow(dt)

cat("Break frequencies (composite):\n")
for (col in COMMS) {
  brk <- dt[[paste0("break_", col)]]
  cat(sprintf("  %s: %d breaks (%.2f%%)\n", col, sum(brk), 100 * mean(brk)))
}

# =====================================================================
# 2. EXPERIMENTAL SETUP
# =====================================================================
TRAIN_WIN    <- 504
REFIT_EVERY  <- 126

refit_points <- seq(TRAIN_WIN, n_total - 1, by = REFIT_EVERY)
cat(sprintf("\nSetup: train=%d, refit=%d, n_refits=%d, n_obs=%d\n",
            TRAIN_WIN, REFIT_EVERY, length(refit_points), n_total))

# Variants to evaluate
variant_names <- c("RA-XGB-Full", "RA-XGB-Regime", "RA-XGB-Vol", "XGB-Base")

# Detection method parameters
TAU_VALS   <- c(0.3, 0.5, 0.7)
KAPPA_VALS <- c(2.0, 2.5, 3.0)

# =====================================================================
# 3. MAIN WALK-FORWARD LOOP (reused from v2, stores regime probs)
# =====================================================================
all_detection_results <- data.frame()

for (com in COMMS) {
  cat("\n========================================\n")
  cat("COMMODITY:", com, "\n")
  cat("========================================\n")

  ret_col <- paste0("ret_", com)
  brk_col <- paste0("break_", com)
  returns <- dt[[ret_col]]
  breaks  <- dt[[brk_col]]
  dates   <- dt$Date

  roll_vol <- rollapply(returns, 63, sd, fill = NA, align = "right")

  # Storage for predictions and regime probs (per variant)
  preds     <- list()
  p_hmm_all <- rep(NA_real_, n_total)
  p_msar_all <- rep(NA_real_, n_total)

  for (vn in variant_names) preds[[vn]] <- rep(NA_real_, n_total)

  # Storage for binary classifier training data
  bin_features_list <- list()
  bin_labels_list   <- list()

  for (ri in seq_along(refit_points)) {
    fp <- refit_points[ri]
    train_start <- max(1, fp - TRAIN_WIN + 1)
    train_end   <- fp
    test_start  <- fp + 1
    test_end    <- min(fp + REFIT_EVERY, n_total)

    if (test_start > n_total) break

    cat(sprintf("  [%d/%d] train: %d-%d | test: %d-%d\n",
                ri, length(refit_points), train_start, train_end,
                test_start, test_end))
    flush.console()

    full_window <- train_start:test_end
    full_ret    <- returns[full_window]
    n_train     <- train_end - train_start + 1
    n_test      <- test_end - test_start + 1

    # ---- FIT RS MODELS (expanding window, causal) ----
    probs_hmm_full   <- fit_hmm_probs(full_ret)
    probs_msar_full  <- fit_msar_probs(full_ret)
    vol_msgarch_full <- fit_msgarch_vol(full_ret)

    p_hmm_train   <- probs_hmm_full[1:n_train]
    p_hmm_test    <- probs_hmm_full[(n_train + 1):(n_train + n_test)]

    p_msar_train  <- probs_msar_full[1:n_train]
    p_msar_test   <- probs_msar_full[(n_train + 1):(n_train + n_test)]

    v_msg_train   <- vol_msgarch_full[1:n_train]
    v_msg_test    <- vol_msgarch_full[(n_train + 1):(n_train + n_test)]

    rv_train      <- roll_vol[train_start:train_end]
    rv_test       <- roll_vol[test_start:test_end]

    train_ret_win <- returns[train_start:train_end]
    lag_train     <- build_lag_matrix(train_ret_win)

    # Store regime probs for test points (for regime-prob detection)
    for (j in 1:n_test) {
      t_abs <- test_start + j - 1
      p_hmm_all[t_abs]  <- ifelse(is.na(p_hmm_test[j]), 0.5, p_hmm_test[j])
      p_msar_all[t_abs] <- ifelse(is.na(p_msar_test[j]), 0.5, p_msar_test[j])
    }

    # Feature matrices for regression variants
    feat_list_train <- list(
      "RA-XGB-Full"   = cbind(lag_train, P_HMM = p_hmm_train,
                              P_MSAR = p_msar_train,
                              Vol_MSG = v_msg_train, RVol = rv_train),
      "RA-XGB-Regime" = cbind(lag_train, P_HMM = p_hmm_train,
                              P_MSAR = p_msar_train),
      "RA-XGB-Vol"    = cbind(lag_train, Vol_MSG = v_msg_train,
                              RVol = rv_train),
      "XGB-Base"      = lag_train
    )

    y_train <- train_ret_win
    xgb_params <- default_xgb_params()

    # ---- TRAIN REGRESSION XGBoost per variant ----
    for (vn in variant_names) {
      X_tr <- feat_list_train[[vn]]
      valid <- complete.cases(X_tr, y_train)
      if (sum(valid) < 50) next

      dtrain <- xgb.DMatrix(data = X_tr[valid, , drop = FALSE],
                             label = y_train[valid])
      xgb_fit <- tryCatch(
        xgb.train(xgb_params, dtrain, nrounds = 200, verbose = 0),
        error = function(e) NULL)
      if (is.null(xgb_fit)) next

      for (j in 1:n_test) {
        t_abs <- test_start + j - 1
        test_lags <- numeric(N_LAGS)
        for (l in 1:N_LAGS) {
          if ((t_abs - l) >= 1) test_lags[l] <- returns[t_abs - l]
        }

        test_feat <- switch(vn,
          "RA-XGB-Full" = c(test_lags,
                            ifelse(is.na(p_hmm_test[j]), 0.5, p_hmm_test[j]),
                            ifelse(is.na(p_msar_test[j]), 0.5, p_msar_test[j]),
                            ifelse(is.na(v_msg_test[j]), sd(train_ret_win), v_msg_test[j]),
                            ifelse(is.na(rv_test[j]), sd(train_ret_win), rv_test[j])),
          "RA-XGB-Regime" = c(test_lags,
                            ifelse(is.na(p_hmm_test[j]), 0.5, p_hmm_test[j]),
                            ifelse(is.na(p_msar_test[j]), 0.5, p_msar_test[j])),
          "RA-XGB-Vol" = c(test_lags,
                            ifelse(is.na(v_msg_test[j]), sd(train_ret_win), v_msg_test[j]),
                            ifelse(is.na(rv_test[j]), sd(train_ret_win), rv_test[j])),
          "XGB-Base" = test_lags
        )

        pred <- tryCatch(
          predict(xgb_fit, matrix(test_feat, nrow = 1)),
          error = function(e) mean(train_ret_win))
        preds[[vn]][t_abs] <- pred
      }
    }

    # ---- COLLECT DATA FOR BINARY CLASSIFIER ----
    # Train features = lags + regime probs + volatility (Full feature set)
    X_bin_train <- cbind(lag_train, P_HMM = p_hmm_train,
                         P_MSAR = p_msar_train,
                         Vol_MSG = v_msg_train, RVol = rv_train)
    y_bin_train <- breaks[train_start:train_end]
    valid_bin <- complete.cases(X_bin_train, y_bin_train)

    if (sum(valid_bin) > 50) {
      bin_features_list[[length(bin_features_list) + 1]] <-
        X_bin_train[valid_bin, , drop = FALSE]
      bin_labels_list[[length(bin_labels_list) + 1]] <-
        as.numeric(y_bin_train[valid_bin])
    }
  }

  # ==================================================================
  # EVALUATION OF DETECTION METHODS
  # ==================================================================
  test_idx <- (TRAIN_WIN + 1):n_total
  act_test <- returns[test_idx]
  brk_test <- breaks[test_idx]

  # ---- Compute RMSE of XGB-Base as reference ----
  prd_base <- preds[["XGB-Base"]][test_idx]
  valid_base <- !is.na(prd_base) & !is.na(act_test)
  rmse_base <- sqrt(mean((act_test[valid_base] - prd_base[valid_base])^2))
  cat(sprintf("\n  RMSE_base (XGB-Base): %.6f\n", rmse_base))

  for (vn in variant_names) {
    prd_test <- preds[[vn]][test_idx]
    valid <- !is.na(prd_test) & !is.na(act_test)
    if (sum(valid) < 100) next

    act <- act_test[valid]
    prd <- prd_test[valid]
    brk <- brk_test[valid]
    rmse_val <- sqrt(mean((act - prd)^2))
    mae_val  <- mean(abs(act - prd))
    resid <- abs(act - prd)
    rsd_t <- rollapply(act, min(63, length(act)), sd, fill = NA,
                       align = "right")

    # ================================================================
    # METHOD 0: RESIDUAL-BASED (original, baseline detection)
    # ================================================================
    pred_brk_resid <- !is.na(rsd_t) & resid > 2.5 * rsd_t
    pred_brk_resid[is.na(pred_brk_resid)] <- FALSE
    ev0 <- evaluate_breaks(pred_brk_resid, brk)

    all_detection_results <- rbind(all_detection_results, data.frame(
      Commodity = com, Variant = vn, Detection = "Residual",
      Param = "2.5", RMSE = round(rmse_val, 6), MAE = round(mae_val, 6),
      Precision = round(ev0$prec, 3), Recall = round(ev0$rec, 3),
      F1 = round(ev0$f1, 3), Lead = round(ev0$lead, 1),
      stringsAsFactors = FALSE))

    # ================================================================
    # METHOD A: REGIME-PROBABILITY DETECTION
    # ================================================================
    p_hmm_test_sub  <- p_hmm_all[test_idx][valid]
    p_msar_test_sub <- p_msar_all[test_idx][valid]

    for (tau in TAU_VALS) {
      # A1: HMM probability
      pred_brk_hmm <- !is.na(p_hmm_test_sub) & p_hmm_test_sub > tau
      pred_brk_hmm[is.na(pred_brk_hmm)] <- FALSE
      ev_a1 <- evaluate_breaks(pred_brk_hmm, brk)

      all_detection_results <- rbind(all_detection_results, data.frame(
        Commodity = com, Variant = vn, Detection = "Regime-HMM",
        Param = as.character(tau), RMSE = round(rmse_val, 6),
        MAE = round(mae_val, 6),
        Precision = round(ev_a1$prec, 3), Recall = round(ev_a1$rec, 3),
        F1 = round(ev_a1$f1, 3), Lead = round(ev_a1$lead, 1),
        stringsAsFactors = FALSE))

      # A2: MS-AR probability
      pred_brk_msar <- !is.na(p_msar_test_sub) & p_msar_test_sub > tau
      pred_brk_msar[is.na(pred_brk_msar)] <- FALSE
      ev_a2 <- evaluate_breaks(pred_brk_msar, brk)

      all_detection_results <- rbind(all_detection_results, data.frame(
        Commodity = com, Variant = vn, Detection = "Regime-MSAR",
        Param = as.character(tau), RMSE = round(rmse_val, 6),
        MAE = round(mae_val, 6),
        Precision = round(ev_a2$prec, 3), Recall = round(ev_a2$rec, 3),
        F1 = round(ev_a2$f1, 3), Lead = round(ev_a2$lead, 1),
        stringsAsFactors = FALSE))

      # A3: Average of HMM + MSAR
      p_avg <- (p_hmm_test_sub + p_msar_test_sub) / 2
      pred_brk_avg <- !is.na(p_avg) & p_avg > tau
      pred_brk_avg[is.na(pred_brk_avg)] <- FALSE
      ev_a3 <- evaluate_breaks(pred_brk_avg, brk)

      all_detection_results <- rbind(all_detection_results, data.frame(
        Commodity = com, Variant = vn, Detection = "Regime-Avg",
        Param = as.character(tau), RMSE = round(rmse_val, 6),
        MAE = round(mae_val, 6),
        Precision = round(ev_a3$prec, 3), Recall = round(ev_a3$rec, 3),
        F1 = round(ev_a3$f1, 3), Lead = round(ev_a3$lead, 1),
        stringsAsFactors = FALSE))
    }

    # ================================================================
    # METHOD C: ADAPTIVE THRESHOLD
    # ================================================================
    for (kappa in KAPPA_VALS) {
      ratio <- ifelse(rmse_val > 0, rmse_base / rmse_val, 1)
      thresh_adapt <- kappa * rsd_t * ratio
      pred_brk_adapt <- !is.na(thresh_adapt) & resid > thresh_adapt
      pred_brk_adapt[is.na(pred_brk_adapt)] <- FALSE
      ev_c <- evaluate_breaks(pred_brk_adapt, brk)

      all_detection_results <- rbind(all_detection_results, data.frame(
        Commodity = com, Variant = vn, Detection = "Adaptive",
        Param = as.character(kappa), RMSE = round(rmse_val, 6),
        MAE = round(mae_val, 6),
        Precision = round(ev_c$prec, 3), Recall = round(ev_c$rec, 3),
        F1 = round(ev_c$f1, 3), Lead = round(ev_c$lead, 1),
        stringsAsFactors = FALSE))
    }
  }

  # ==================================================================
  # METHOD B: BINARY XGBOOST CLASSIFIER (walk-forward)
  # ==================================================================
  cat("\n  Training binary XGBoost classifier...\n")

  # Re-run walk-forward for binary classifier
  bin_preds <- rep(NA_real_, n_total)

  for (ri in seq_along(refit_points)) {
    fp <- refit_points[ri]
    train_start <- max(1, fp - TRAIN_WIN + 1)
    train_end   <- fp
    test_start  <- fp + 1
    test_end    <- min(fp + REFIT_EVERY, n_total)

    if (test_start > n_total) break

    full_window <- train_start:test_end
    full_ret    <- returns[full_window]
    n_train     <- train_end - train_start + 1
    n_test      <- test_end - test_start + 1

    # Use cached regime probs (already computed above)
    # Rebuild features for train
    lag_train <- build_lag_matrix(returns[train_start:train_end])

    # Approximate regime probs for train from stored global arrays
    # (these were filled during the main loop)
    p_hmm_tr  <- p_hmm_all[train_start:train_end]
    p_msar_tr <- p_msar_all[train_start:train_end]
    rv_tr     <- roll_vol[train_start:train_end]

    # For MS-GARCH vol, recompute on train window
    v_msg_tr <- fit_msgarch_vol(returns[train_start:train_end])

    X_bin <- cbind(lag_train, P_HMM = p_hmm_tr, P_MSAR = p_msar_tr,
                   Vol_MSG = v_msg_tr, RVol = rv_tr)
    y_bin <- as.numeric(breaks[train_start:train_end])

    valid_bin <- complete.cases(X_bin, y_bin)
    if (sum(valid_bin) < 50) next

    n_pos <- sum(y_bin[valid_bin] == 1)
    n_neg <- sum(y_bin[valid_bin] == 0)
    spw <- ifelse(n_pos > 0, n_neg / n_pos, 1)

    bin_params <- list(
      objective = "binary:logistic",
      max_depth = 4, eta = 0.05,
      subsample = 0.8, colsample_bytree = 0.8,
      scale_pos_weight = spw, nthread = 1
    )

    dbin <- xgb.DMatrix(data = X_bin[valid_bin, , drop = FALSE],
                        label = y_bin[valid_bin])
    bin_fit <- tryCatch(
      xgb.train(bin_params, dbin, nrounds = 200, verbose = 0),
      error = function(e) NULL)
    if (is.null(bin_fit)) next

    # Predict on test
    for (j in 1:n_test) {
      t_abs <- test_start + j - 1
      test_lags <- numeric(N_LAGS)
      for (l in 1:N_LAGS) {
        if ((t_abs - l) >= 1) test_lags[l] <- returns[t_abs - l]
      }

      test_feat <- c(test_lags,
                     ifelse(is.na(p_hmm_all[t_abs]), 0.5, p_hmm_all[t_abs]),
                     ifelse(is.na(p_msar_all[t_abs]), 0.5, p_msar_all[t_abs]),
                     ifelse(is.na(roll_vol[t_abs]), sd(returns[train_start:train_end]),
                            roll_vol[t_abs]),
                     ifelse(is.na(roll_vol[t_abs]), sd(returns[train_start:train_end]),
                            roll_vol[t_abs]))

      bin_preds[t_abs] <- tryCatch(
        predict(bin_fit, matrix(test_feat, nrow = 1)),
        error = function(e) 0.5)
    }
  }

  # Evaluate binary classifier at different thresholds
  bin_test <- bin_preds[test_idx]
  valid_bin_test <- !is.na(bin_test)

  for (tau in TAU_VALS) {
    pred_brk_bin <- rep(FALSE, length(bin_test))
    pred_brk_bin[valid_bin_test] <- bin_test[valid_bin_test] > tau
    ev_b <- evaluate_breaks(pred_brk_bin, brk_test)

    # Binary classifier is independent of regression variant
    all_detection_results <- rbind(all_detection_results, data.frame(
      Commodity = com, Variant = "Binary-XGB",
      Detection = "Binary-Classifier",
      Param = as.character(tau),
      RMSE = NA, MAE = NA,
      Precision = round(ev_b$prec, 3), Recall = round(ev_b$rec, 3),
      F1 = round(ev_b$f1, 3), Lead = round(ev_b$lead, 1),
      stringsAsFactors = FALSE))
  }
}

# =====================================================================
# 4. SUMMARY TABLES
# =====================================================================
cat("\n================================================================\n")
cat("DETECTION METHOD COMPARISON\n")
cat("================================================================\n\n")

# Full comparison table
write.csv(all_detection_results,
          file.path(OUTPUT_DIR, "table_detection_comparison.csv"),
          row.names = FALSE)
cat("Saved: table_detection_comparison.csv\n")

# Summary: average across commodities by (Detection, Param, Variant)
det_summary <- all_detection_results %>%
  group_by(Detection, Param, Variant) %>%
  summarise(
    Avg_RMSE = round(mean(RMSE, na.rm = TRUE), 6),
    Avg_F1   = round(mean(F1, na.rm = TRUE), 3),
    Avg_Prec = round(mean(Precision, na.rm = TRUE), 3),
    Avg_Rec  = round(mean(Recall, na.rm = TRUE), 3),
    Avg_Lead = round(mean(Lead, na.rm = TRUE), 1),
    .groups = "drop") %>%
  arrange(desc(Avg_F1))

cat("\nTop 15 detection configurations by F1:\n")
print(head(det_summary, 15))

write.csv(det_summary,
          file.path(OUTPUT_DIR, "table_detection_summary.csv"),
          row.names = FALSE)

# Best config per detection method
best_per_method <- det_summary %>%
  group_by(Detection) %>%
  slice_max(Avg_F1, n = 1) %>%
  ungroup() %>%
  arrange(desc(Avg_F1))

cat("\nBest configuration per detection method:\n")
print(best_per_method)

write.csv(best_per_method,
          file.path(OUTPUT_DIR, "table_v3_best_detection.csv"),
          row.names = FALSE)

# =====================================================================
# 5. PLOTS
# =====================================================================
cat("\n--- Generating detection comparison plots ---\n")

# 5.1 Bar chart: F1 by detection method (best config each)
p_det <- ggplot(best_per_method,
                aes(x = reorder(paste(Detection, Param, Variant, sep = " | "),
                                Avg_F1),
                    y = Avg_F1, fill = Detection)) +
  geom_bar(stat = "identity", alpha = 0.85, width = 0.7) +
  geom_text(aes(label = sprintf("%.3f", Avg_F1)), hjust = -0.1, size = 3.5) +
  coord_flip() +
  scale_fill_brewer(palette = "Set2") +
  labs(title = "Break Detection: Best Configuration per Method",
       subtitle = "Average F1 across Corn, Soybeans, Wheat",
       x = NULL, y = "Average F1 Score") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "right",
        plot.title = element_text(face = "bold"))
ggsave(file.path(OUTPUT_DIR, "fig_detection_methods.png"), p_det,
       width = 12, height = 6, dpi = 300)

# 5.2 Heatmap: F1 x (Detection method x threshold)
# Filter to RA-XGB-Full + Binary for cleaner heatmap
heatmap_data <- det_summary %>%
  filter(Variant %in% c("RA-XGB-Full", "Binary-XGB")) %>%
  mutate(Config = paste0(Detection, " (", Param, ")"))

if (nrow(heatmap_data) > 0) {
  p_heat <- ggplot(heatmap_data,
                   aes(x = Variant, y = reorder(Config, Avg_F1),
                       fill = Avg_F1)) +
    geom_tile(color = "white", linewidth = 0.5) +
    geom_text(aes(label = sprintf("%.3f", Avg_F1)), size = 3.2) +
    scale_fill_gradient2(low = "#E74C3C", mid = "#F39C12", high = "#27AE60",
                         midpoint = median(heatmap_data$Avg_F1, na.rm = TRUE),
                         name = "F1") +
    labs(title = "Detection Performance Heatmap",
         subtitle = "F1 Score by Method and Threshold",
         x = NULL, y = NULL) +
    theme_minimal(base_size = 11) +
    theme(plot.title = element_text(face = "bold"),
          axis.text.x = element_text(angle = 30, hjust = 1))
  ggsave(file.path(OUTPUT_DIR, "fig_detection_heatmap.png"), p_heat,
         width = 10, height = 8, dpi = 300)
}

# 5.3 Precision-Recall scatter (all methods)
pr_data <- det_summary %>%
  filter(!is.na(Avg_Prec) & !is.na(Avg_Rec))

if (nrow(pr_data) > 0) {
  p_pr <- ggplot(pr_data, aes(x = Avg_Rec, y = Avg_Prec,
                               color = Detection, shape = Variant)) +
    geom_point(size = 3.5, alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed",
                color = "grey50", alpha = 0.5) +
    scale_color_brewer(palette = "Set2") +
    labs(title = "Precision-Recall Trade-off: All Detection Methods",
         subtitle = "Each point = (Detection method, threshold, model variant)",
         x = "Average Recall", y = "Average Precision") +
    coord_cartesian(xlim = c(0, 1), ylim = c(0, 1)) +
    theme_minimal(base_size = 12) +
    theme(plot.title = element_text(face = "bold"),
          legend.position = "right")
  ggsave(file.path(OUTPUT_DIR, "fig_detection_pr_curve.png"), p_pr,
         width = 10, height = 7, dpi = 300)
}

# =====================================================================
# 6. DONE
# =====================================================================
cat("\n================================================================\n")
cat("HYBRID MODEL v3 COMPLETE\n")
cat("================================================================\n")
cat("Output files:\n")
cat("  - table_detection_comparison.csv  (all combinations)\n")
cat("  - table_detection_summary.csv     (averaged across commodities)\n")
cat("  - table_v3_best_detection.csv     (best per method)\n")
cat("  - fig_detection_methods.png       (bar chart)\n")
cat("  - fig_detection_heatmap.png       (heatmap)\n")
cat("  - fig_detection_pr_curve.png      (precision-recall)\n")
