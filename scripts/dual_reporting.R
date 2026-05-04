########################################################################
# dual_reporting.R — Evaluate break detection against BOTH break
# definitions (composite vs structural-only) for XGB-Base and RA-XGB-Full
#
# Self-contained: runs its own walk-forward for all commodities.
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

cat("================================================================\n")
cat("DUAL REPORTING: Composite vs Structural-Only Break Definitions\n")
cat("================================================================\n\n")

# =====================================================================
# 1. LOAD DATA AND COMPUTE BOTH BREAK TYPES
# =====================================================================
raw <- fread(file.path(DATA_DIR, "commodity_prices.csv"))
raw[, Date := as.Date(Date)]

for (col in COMMS) {
  raw[[col]] <- na.locf(raw[[col]], na.rm = FALSE)
  raw[[col]] <- na.locf(raw[[col]], fromLast = TRUE, na.rm = FALSE)
  raw[[paste0("ret_", col)]] <- c(NA, diff(log(raw[[col]])))
}
dt <- raw[-1, ]
n_total <- nrow(dt)

for (col in COMMS) {
  ret <- dt[[paste0("ret_", col)]]
  rsd <- rollapply(ret, ROLLING_WINDOW, sd, fill = NA, align = "right")
  rmn <- rollapply(ret, ROLLING_WINDOW, mean, fill = NA, align = "right")

  spk <- abs(ret - rmn) > SPIKE_THRESH * rsd
  spk[is.na(spk)] <- FALSE

  break_composite <- spk
  break_structural <- rep(FALSE, length(ret))

  log_prices <- log(dt[[col]])
  dates <- dt$Date
  n <- length(ret)

  bp_dates <- tryCatch({
    weekly_idx <- seq(1, n, by = 5)
    lp_weekly <- log_prices[weekly_idx]
    bp <- breakpoints(lp_weekly ~ 1, h = 26, breaks = 3)
    if (any(!is.na(bp$breakpoints))) {
      bp_orig_idx <- weekly_idx[bp$breakpoints]
      dates[bp_orig_idx]
    } else as.Date(character(0))
  }, error = function(e) as.Date(character(0)))

  for (bp_date in bp_dates) {
    idx <- which(abs(as.numeric(dates - bp_date)) <= 5)
    break_composite[idx] <- TRUE
    break_structural[idx] <- TRUE
  }

  cp_dates <- tryCatch({
    cpt <- cpt.var(ret[!is.na(ret)], method = "PELT",
                   penalty = "SIC", minseglen = 21)
    cp_locs <- cpts(cpt)
    valid_idx <- which(!is.na(ret))
    dates[valid_idx[cp_locs]]
  }, error = function(e) as.Date(character(0)))

  for (cp_date in cp_dates) {
    idx <- which(abs(as.numeric(dates - cp_date)) <= 5)
    break_composite[idx] <- TRUE
    break_structural[idx] <- TRUE
  }

  dt[[paste0("break_composite_", col)]] <- break_composite
  dt[[paste0("break_structural_", col)]] <- break_structural

  cat(sprintf("  %s: composite=%.2f%%, structural=%.2f%%\n",
              col, 100 * mean(break_composite), 100 * mean(break_structural)))
}

# =====================================================================
# 2. RUN WALK-FORWARD FOR BOTH XGB-BASE AND RA-XGB-FULL
# =====================================================================
cat("\n================================================================\n")
cat("Running walk-forward for XGB-Base and RA-XGB-Full...\n")
cat("================================================================\n\n")

TRAIN_WIN   <- 504
REFIT_EVERY <- 126
refit_points <- seq(TRAIN_WIN, n_total - 1, by = REFIT_EVERY)

dual_results <- data.frame()

for (com in COMMS) {
  cat(sprintf("\n  Walk-forward: %s\n", com))

  ret_col <- paste0("ret_", com)
  returns <- dt[[ret_col]]
  brk_composite <- dt[[paste0("break_composite_", com)]]
  brk_structural <- dt[[paste0("break_structural_", com)]]
  roll_vol <- rollapply(returns, 63, sd, fill = NA, align = "right")

  preds_base <- rep(NA_real_, n_total)
  preds_full <- rep(NA_real_, n_total)

  for (ri in seq_along(refit_points)) {
    fp <- refit_points[ri]
    train_start <- max(1, fp - TRAIN_WIN + 1)
    train_end   <- fp
    test_start  <- fp + 1
    test_end    <- min(fp + REFIT_EVERY, n_total)
    if (test_start > n_total) break

    if (ri %% 10 == 1) {
      cat(sprintf("    [%d/%d] train: %d-%d | test: %d-%d\n",
                  ri, length(refit_points), train_start, train_end,
                  test_start, test_end))
      flush.console()
    }

    full_window <- train_start:test_end
    full_ret    <- returns[full_window]
    n_train     <- train_end - train_start + 1
    n_test      <- test_end - test_start + 1

    train_ret <- returns[train_start:train_end]
    rv_train  <- roll_vol[train_start:train_end]
    rv_test   <- roll_vol[test_start:test_end]

    # --- XGB-Base ---
    lag_train <- build_lag_matrix(train_ret)
    y_train <- train_ret
    valid_b <- complete.cases(lag_train, y_train)
    xgb_base <- NULL
    if (sum(valid_b) >= 50) {
      xgb_params <- default_xgb_params()
      dtrain_b <- xgb.DMatrix(data = lag_train[valid_b, , drop = FALSE], label = y_train[valid_b])
      xgb_base <- tryCatch(xgb.train(xgb_params, dtrain_b, nrounds = 200, verbose = 0),
                            error = function(e) NULL)
    }

    # --- RA-XGB-Full ---
    probs_hmm   <- fit_hmm_probs(full_ret)
    probs_msar  <- fit_msar_probs(full_ret)
    vol_msgarch <- fit_msgarch_vol(full_ret)

    p_hmm_train  <- probs_hmm[1:n_train]
    p_hmm_test   <- probs_hmm[(n_train + 1):(n_train + n_test)]
    p_msar_train <- probs_msar[1:n_train]
    p_msar_test  <- probs_msar[(n_train + 1):(n_train + n_test)]
    v_msg_train  <- vol_msgarch[1:n_train]
    v_msg_test   <- vol_msgarch[(n_train + 1):(n_train + n_test)]

    X_full_tr <- cbind(lag_train, P_HMM = p_hmm_train, P_MSAR = p_msar_train,
                       Vol_MSG = v_msg_train, RVol = rv_train)
    valid_f <- complete.cases(X_full_tr, y_train)
    xgb_full <- NULL
    if (sum(valid_f) >= 50) {
      dtrain_f <- xgb.DMatrix(data = X_full_tr[valid_f, , drop = FALSE], label = y_train[valid_f])
      xgb_full <- tryCatch(xgb.train(xgb_params, dtrain_f, nrounds = 200, verbose = 0),
                            error = function(e) NULL)
    }

    for (j in 1:n_test) {
      t_abs <- test_start + j - 1
      test_lags <- numeric(N_LAGS)
      for (l in 1:N_LAGS) {
        if ((t_abs - l) >= 1) test_lags[l] <- returns[t_abs - l]
      }

      if (!is.null(xgb_base)) {
        preds_base[t_abs] <- tryCatch(
          predict(xgb_base, matrix(test_lags, nrow = 1)),
          error = function(e) mean(train_ret))
      }

      if (!is.null(xgb_full)) {
        test_feat <- c(test_lags,
                       ifelse(is.na(p_hmm_test[j]), 0.5, p_hmm_test[j]),
                       ifelse(is.na(p_msar_test[j]), 0.5, p_msar_test[j]),
                       ifelse(is.na(v_msg_test[j]), sd(train_ret), v_msg_test[j]),
                       ifelse(is.na(rv_test[j]), sd(train_ret), rv_test[j]))
        preds_full[t_abs] <- tryCatch(
          predict(xgb_full, matrix(test_feat, nrow = 1)),
          error = function(e) mean(train_ret))
      }
    }
  }

  # Evaluate both models against both break types
  test_idx <- (TRAIN_WIN + 1):n_total

  for (model_name in c("XGB-Base", "RA-XGB-Full")) {
    prd_all <- if (model_name == "XGB-Base") preds_base else preds_full
    act_test <- returns[test_idx]
    prd_test <- prd_all[test_idx]
    valid <- !is.na(prd_test) & !is.na(act_test)

    if (sum(valid) < 100) {
      cat(sprintf("    %s: insufficient valid predictions (%d)\n", model_name, sum(valid)))
      next
    }

    act_v <- act_test[valid]
    prd_v <- prd_test[valid]
    rmse_val <- sqrt(mean((act_v - prd_v)^2))

    rsd_t <- rollapply(act_v, min(63, length(act_v)), sd, fill = NA, align = "right")
    resid <- abs(act_v - prd_v)
    pred_brk <- !is.na(rsd_t) & resid > 2.5 * rsd_t
    pred_brk[is.na(pred_brk)] <- FALSE

    brk_comp_v <- brk_composite[test_idx][valid]
    brk_struc_v <- brk_structural[test_idx][valid]

    for (brk_type in c("Composite", "Structural")) {
      brk_actual <- if (brk_type == "Composite") brk_comp_v else brk_struc_v
      ev <- evaluate_breaks(pred_brk, brk_actual)

      dual_results <- rbind(dual_results, data.frame(
        Commodity = com, Model = model_name, Break_Type = brk_type,
        RMSE = round(rmse_val, 5),
        Precision = round(ev$prec, 3), Recall = round(ev$rec, 3),
        F1 = round(ev$f1, 3), Lead = round(ev$lead, 1),
        Break_Rate = round(100 * mean(brk_actual), 2),
        N_Breaks = sum(brk_actual), stringsAsFactors = FALSE))

      cat(sprintf("    %s [%s]: F1=%.3f Prec=%.3f Rec=%.3f\n",
                  model_name, brk_type, ev$f1, ev$prec, ev$rec))
    }
  }
}

# =====================================================================
# 3. SUMMARY TABLE
# =====================================================================
cat("\n================================================================\n")
cat("DUAL REPORTING SUMMARY\n")
cat("================================================================\n\n")

summary_dual <- dual_results %>%
  group_by(Model, Break_Type) %>%
  summarise(
    Avg_RMSE = round(mean(RMSE), 5),
    Avg_Precision = round(mean(Precision), 3),
    Avg_Recall = round(mean(Recall), 3),
    Avg_F1 = round(mean(F1), 3),
    Avg_Lead = round(mean(Lead, na.rm = TRUE), 1),
    Avg_Break_Rate = round(mean(Break_Rate), 2),
    .groups = "drop"
  ) %>%
  arrange(Model, Break_Type)

print(summary_dual)

f1_comparison <- summary_dual %>%
  select(Model, Break_Type, Avg_F1) %>%
  pivot_wider(names_from = Break_Type, values_from = Avg_F1) %>%
  mutate(F1_Drop_Pct = round(100 * (1 - Structural / Composite), 1))

cat("\n--- F1 Drop: Composite -> Structural-Only ---\n")
print(f1_comparison)

# =====================================================================
# 4. SAVE
# =====================================================================
write.csv(dual_results, file.path(OUTPUT_DIR, "table_dual_reporting_detail.csv"),
          row.names = FALSE)
write.csv(summary_dual, file.path(OUTPUT_DIR, "table_dual_reporting_summary.csv"),
          row.names = FALSE)

cat("\n================================================================\n")
cat("DUAL REPORTING COMPLETE\n")
cat("================================================================\n")
cat("Output files:\n")
cat("  - table_dual_reporting_detail.csv\n")
cat("  - table_dual_reporting_summary.csv\n")
