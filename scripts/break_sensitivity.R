########################################################################
# break_sensitivity.R — Sensitivity Analysis on Break Definition
#
# Tests detection performance using:
#   (A) Full composite: Bai-Perron + PELT + threshold spikes (original)
#   (B) Structural only: Bai-Perron + PELT (no threshold component)
#
# This addresses reviewer concern about circularity
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

suppressPackageStartupMessages({
  library(xgboost)
  library(strucchange)
  library(changepoint)
})

TRAIN_WIN   <- 504
REFIT_EVERY <- 126

cat("================================================================\n")
cat("BREAK DEFINITION SENSITIVITY ANALYSIS\n")
cat("================================================================\n\n")

# =====================================================================
# 1. LOAD DATA AND CREATE ALTERNATIVE BREAK DEFINITIONS
# =====================================================================

dat <- load_and_prepare_data()
results <- list()

for (comm in COMMS) {
  cat(sprintf("\n--- %s ---\n", comm))

  # Extract commodity-specific columns from wide-format dat
  ret_col   <- paste0("ret_", comm)
  break_col <- paste0("break_", comm)

  dates   <- as.Date(dat$Date)
  prices  <- dat[[comm]]
  returns <- dat[[ret_col]]
  n       <- length(returns)

  # Compute LogPrice from prices
  log_prices <- log(prices)

  # --- Component (i): Bai-Perron structural breaks ---
  # Use weekly subsampling (every 5th obs) for computational tractability
  # Bai-Perron is O(n^2); 4050 daily obs is prohibitive, ~810 weekly is fast
  bp_breaks <- rep(FALSE, n)
  bp_ok <- FALSE
  tryCatch({
    valid_lp <- which(!is.na(log_prices))
    if (length(valid_lp) > 130) {
      # Subsample every 5th observation for speed
      sub_idx <- seq(1, length(valid_lp), by = 5)
      sub_lp <- log_prices[valid_lp[sub_idx]]
      bp <- breakpoints(sub_lp ~ 1, h = 13, breaks = 5)  # h=13 ~ 63/5
      if (!is.na(bp$breakpoints[1])) {
        # Map subsampled breakpoints back to original daily indices
        bp_sub_idx <- sub_idx[bp$breakpoints]
        bp_orig <- valid_lp[bp_sub_idx]
        for (b in bp_orig) {
          window <- max(1, b - 5):min(n, b + 5)
          bp_breaks[window] <- TRUE
        }
        cat(sprintf("  Bai-Perron: %d breakpoints (weekly subsample)\n", length(bp$breakpoints)))
        bp_ok <- TRUE
      } else {
        cat("  Bai-Perron: no breakpoints found\n")
      }
    } else {
      cat("  Bai-Perron: insufficient valid data\n")
    }
  }, error = function(e) cat(sprintf("  Bai-Perron: failed (%s)\n", conditionMessage(e))))

  # --- Component (ii): PELT changepoints ---
  pelt_breaks <- rep(FALSE, n)
  pelt_ok <- FALSE
  tryCatch({
    # Remove NAs from returns for PELT
    valid_ret <- which(!is.na(returns))
    if (length(valid_ret) > 130) {
      cp <- cpt.var(returns[valid_ret], method = "PELT", penalty = "SIC", minseglen = 63)
      cps <- cpts(cp)
      if (length(cps) > 0) {
        # Map back to original indices
        cp_orig <- valid_ret[cps]
        for (b in cp_orig) {
          window <- max(1, b - 5):min(n, b + 5)
          pelt_breaks[window] <- TRUE
        }
        cat(sprintf("  PELT: %d changepoints\n", length(cps)))
        pelt_ok <- TRUE
      } else {
        cat("  PELT: no changepoints found\n")
      }
    } else {
      cat("  PELT: insufficient valid data\n")
    }
  }, error = function(e) cat(sprintf("  PELT: failed (%s)\n", conditionMessage(e))))

  # --- Component (iii): Threshold spikes ---
  thresh_breaks <- rep(FALSE, n)
  roll_mean <- rep(NA, n)
  roll_sd <- rep(NA, n)
  for (t in (ROLLING_WINDOW + 1):n) {
    window_returns <- returns[(t - ROLLING_WINDOW):(t - 1)]
    # Handle NAs in the rolling window
    window_returns <- window_returns[!is.na(window_returns)]
    if (length(window_returns) >= 10) {
      roll_mean[t] <- mean(window_returns)
      roll_sd[t] <- sd(window_returns)
    }
  }
  for (t in (ROLLING_WINDOW + 1):n) {
    if (!is.na(roll_sd[t]) && roll_sd[t] > 0 && !is.na(returns[t])) {
      if (abs(returns[t] - roll_mean[t]) > SPIKE_THRESH * roll_sd[t]) {
        thresh_breaks[t] <- TRUE
      }
    }
  }

  # --- Definition A: Full composite (original) ---
  break_A <- (bp_breaks | pelt_breaks | thresh_breaks)

  # --- Definition B: Structural only (no threshold) ---
  # If both BP and PELT failed, Definition B has no breaks — skip it
  if (bp_ok || pelt_ok) {
    break_B <- (bp_breaks | pelt_breaks)
  } else {
    cat("  WARNING: Both Bai-Perron and PELT failed. Definition B = threshold only.\n")
    break_B <- thresh_breaks  # fallback: use threshold as structural proxy
  }

  cat(sprintf("  Break rates: A(full)=%.2f%%, B(structural)=%.2f%%\n",
              mean(break_A) * 100, mean(break_B) * 100))

  # =====================================================================
  # 2. RUN WALK-FORWARD XGB-BASE WITH BOTH DEFINITIONS
  # =====================================================================

  for (def_name in c("Full_Composite", "Structural_Only")) {
    breaks_vec <- if (def_name == "Full_Composite") break_A else break_B

    all_preds <- numeric(0)
    all_actuals <- numeric(0)
    all_breaks <- logical(0)
    all_dates <- as.Date(character(0))

    start_idx <- TRAIN_WIN + 1
    refit_points <- seq(start_idx, n - 1, by = REFIT_EVERY)

    for (rp_i in seq_along(refit_points)) {
      rp <- refit_points[rp_i]
      end_test <- if (rp_i < length(refit_points)) refit_points[rp_i + 1] - 1 else n

      train_start <- max(1, rp - TRAIN_WIN)
      train_end <- rp - 1

      # Build lag matrix for XGB-Base (lags only)
      X_all <- build_lag_matrix(returns, N_LAGS)
      y_all <- returns[(N_LAGS + 1):n]

      train_idx <- (train_start):(train_end - N_LAGS)
      test_idx <- (rp - N_LAGS):(end_test - N_LAGS)

      valid_train <- train_idx[train_idx >= 1 & train_idx <= length(y_all)]
      valid_test <- test_idx[test_idx >= 1 & test_idx <= length(y_all)]

      if (length(valid_train) < 50 || length(valid_test) == 0) next

      # Remove rows with NA in X or y for training
      train_complete <- complete.cases(X_all[valid_train, , drop = FALSE],
                                        y_all[valid_train])
      valid_train <- valid_train[train_complete]
      if (length(valid_train) < 50) next

      dtrain <- xgb.DMatrix(data = X_all[valid_train, , drop = FALSE],
                            label = y_all[valid_train])
      dtest  <- xgb.DMatrix(data = X_all[valid_test, , drop = FALSE])

      params <- list(
        objective = "reg:squarederror",
        max_depth = 4, eta = 0.05, subsample = 0.8,
        nthread = 1, verbosity = 0
      )

      model <- xgb.train(params, dtrain, nrounds = 200, verbose = 0)
      preds_test <- predict(model, dtest)

      actual_idx <- valid_test + N_LAGS
      actual_idx <- actual_idx[actual_idx <= n]
      preds_test <- preds_test[1:length(actual_idx)]

      all_preds <- c(all_preds, preds_test)
      all_actuals <- c(all_actuals, returns[actual_idx])
      all_breaks <- c(all_breaks, breaks_vec[actual_idx])
      all_dates <- c(all_dates, dates[actual_idx])
    }

    if (length(all_preds) == 0) {
      cat(sprintf("  %s [%s]: No predictions generated, skipping\n", comm, def_name))
      next
    }

    # Evaluate with standard residual detection (kappa = 2.5)
    residuals <- all_actuals - all_preds

    # Rolling vol on predictions
    n_pred <- length(all_preds)
    roll_vol_pred <- rep(NA, n_pred)
    for (i in (min(63, n_pred) + 1):n_pred) {
      start_w <- max(1, i - 63)
      roll_vol_pred[i] <- sd(all_actuals[start_w:(i - 1)], na.rm = TRUE)
    }

    # Detect breaks
    detected <- rep(FALSE, n_pred)
    for (i in 1:n_pred) {
      if (!is.na(roll_vol_pred[i]) && roll_vol_pred[i] > 0 && !is.na(residuals[i])) {
        if (abs(residuals[i]) > 2.5 * roll_vol_pred[i]) {
          detected[i] <- TRUE
        }
      }
    }

    # Evaluate with +/-5 day matching
    # evaluate_breaks() returns: prec, rec, f1, lead (NOT precision, recall, lead_time)
    eval_result <- evaluate_breaks(detected, all_breaks, tol = 5)

    rmse <- sqrt(mean(residuals^2, na.rm = TRUE))

    results[[length(results) + 1]] <- data.frame(
      Commodity = comm,
      Definition = def_name,
      Break_Rate = mean(breaks_vec) * 100,
      RMSE = round(rmse, 5),
      Precision = round(eval_result$prec, 3),
      Recall = round(eval_result$rec, 3),
      F1 = round(eval_result$f1, 3),
      Lead = round(ifelse(is.na(eval_result$lead), 0, eval_result$lead), 1),
      stringsAsFactors = FALSE
    )

    cat(sprintf("  %s [%s]: F1=%.3f P=%.3f R=%.3f Break%%=%.2f%%\n",
                comm, def_name, eval_result$f1, eval_result$prec,
                eval_result$rec, mean(breaks_vec) * 100))
  }
}

# =====================================================================
# 3. SAVE RESULTS
# =====================================================================

results_df <- do.call(rbind, results)

# Summary averaged across commodities
summary_df <- aggregate(
  cbind(Break_Rate, RMSE, Precision, Recall, F1, Lead) ~ Definition,
  data = results_df, FUN = mean
)
summary_df[, 3:7] <- round(summary_df[, 3:7], 3)

cat("\n\n=== SUMMARY (averaged across commodities) ===\n")
print(summary_df)

write.csv(results_df, file.path(OUTPUT_DIR, "table_break_sensitivity.csv"),
          row.names = FALSE)
write.csv(summary_df, file.path(OUTPUT_DIR, "table_break_sensitivity_summary.csv"),
          row.names = FALSE)

cat("\n================================================================\n")
cat("BREAK SENSITIVITY ANALYSIS COMPLETE\n")
cat("================================================================\n")
