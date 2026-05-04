########################################################################
# ffnn_baseline.R — Feed-Forward Neural Network Baseline
#
# Provides a deep learning baseline (FFNN via nnet) using the same
# walk-forward validation protocol as hybrid_model_v2.R.
#
# Protocol:
#   - 504-day training window, refit every 126 days
#   - 5 lagged returns as input
#   - Single hidden layer with 10 neurons
#   - Same break detection (residual-based, kappa=2.5)
#
# Required packages: nnet (base R), plus utils.R dependencies
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

suppressPackageStartupMessages({
  library(nnet)
})

cat("================================================================\n")
cat("FFNN BASELINE — Feed-Forward Neural Network\n")
cat("================================================================\n\n")

# =====================================================================
# 1. SETTINGS
# =====================================================================
TRAIN_WIN  <- 504
REFIT_FREQ <- 126
KAPPA      <- SPIKE_THRESH  # 2.5

# =====================================================================
# 2. LOAD DATA
# =====================================================================
cat("--- Loading data ---\n")
dt <- load_and_prepare_data()
cat(sprintf("Data: %d observations, %s to %s\n",
            nrow(dt), min(dt$Date), max(dt$Date)))

# =====================================================================
# 3. WALK-FORWARD VALIDATION
# =====================================================================
cat("\n--- Walk-forward validation ---\n")

results_all <- data.frame()

for (com in COMMS) {
  cat(sprintf("\n=== %s ===\n", com))

  ret <- dt[[paste0("ret_", com)]]
  brk <- dt[[paste0("break_", com)]]
  n <- length(ret)

  # Build lag matrix
  X <- build_lag_matrix(ret, N_LAGS)

  # Refit points
  start_idx <- TRAIN_WIN + 1
  refit_points <- seq(start_idx, n, by = REFIT_FREQ)
  if (tail(refit_points, 1) < n) refit_points <- c(refit_points, n)

  preds_ffnn <- rep(NA, n)
  preds_lm   <- rep(NA, n)  # Linear regression for comparison

  for (rp_idx in seq_along(refit_points)) {
    rp <- refit_points[rp_idx]
    end_test <- if (rp_idx < length(refit_points)) refit_points[rp_idx + 1] - 1 else n

    # Training window
    train_end <- rp - 1
    train_start <- max(1, train_end - TRAIN_WIN + 1)

    train_idx <- train_start:train_end
    test_idx <- rp:end_test

    # Get complete cases for training
    X_train <- X[train_idx, , drop = FALSE]
    y_train <- ret[train_idx]
    complete_train <- complete.cases(X_train) & !is.na(y_train)
    X_train <- X_train[complete_train, , drop = FALSE]
    y_train <- y_train[complete_train]

    if (length(y_train) < 50) next

    # Scale features (important for NN)
    x_means <- colMeans(X_train)
    x_sds <- apply(X_train, 2, sd)
    x_sds[x_sds == 0] <- 1
    y_mean <- mean(y_train)
    y_sd <- sd(y_train)
    if (y_sd == 0) y_sd <- 1

    X_train_scaled <- scale(X_train, center = x_means, scale = x_sds)
    y_train_scaled <- (y_train - y_mean) / y_sd

    # --- FFNN: single hidden layer, 10 neurons ---
    ffnn_fit <- tryCatch({
      nnet(X_train_scaled, y_train_scaled,
           size = 10, linout = TRUE,
           maxit = 500, trace = FALSE,
           decay = 0.01)
    }, error = function(e) NULL)

    # --- Linear regression baseline ---
    train_df <- data.frame(y = y_train, X_train)
    lm_fit <- tryCatch(lm(y ~ ., data = train_df), error = function(e) NULL)

    # Predict test set
    for (ti in test_idx) {
      if (ti > n) break
      x_test <- X[ti, , drop = FALSE]
      if (any(is.na(x_test))) next

      # FFNN prediction
      if (!is.null(ffnn_fit)) {
        x_test_scaled <- scale(x_test, center = x_means, scale = x_sds)
        pred_scaled <- predict(ffnn_fit, x_test_scaled)
        preds_ffnn[ti] <- pred_scaled * y_sd + y_mean
      }

      # LM prediction
      if (!is.null(lm_fit)) {
        test_df <- data.frame(x_test)
        names(test_df) <- paste0("lag", 1:N_LAGS)
        preds_lm[ti] <- predict(lm_fit, test_df)
      }
    }

    if (rp_idx %% 5 == 0 || rp_idx == length(refit_points)) {
      cat(sprintf("  Refit %d/%d (train: %d-%d, test: %d-%d)\n",
                  rp_idx, length(refit_points),
                  train_start, train_end, rp, end_test))
    }
  }

  # Compute metrics for both models
  valid <- !is.na(preds_ffnn) & !is.na(ret) & !is.na(brk)

  for (model_name in c("FFNN", "LM")) {
    preds <- if (model_name == "FFNN") preds_ffnn else preds_lm
    valid_m <- valid & !is.na(preds)

    if (sum(valid_m) < 100) next

    residuals <- ret[valid_m] - preds[valid_m]
    rmse <- sqrt(mean(residuals^2))
    mae <- mean(abs(residuals))

    # Rolling std for detection
    roll_sd <- rollapply(residuals, ROLLING_WINDOW, sd, fill = NA, align = "right")
    detected <- abs(residuals) > KAPPA * roll_sd
    detected[is.na(detected)] <- FALSE

    # Evaluate break detection
    eval <- evaluate_breaks(detected, brk[valid_m])

    results_all <- rbind(results_all, data.frame(
      Commodity = com, Model = model_name,
      RMSE = round(rmse, 5),
      MAE = round(mae, 5),
      Precision = round(eval$prec, 3),
      Recall = round(eval$rec, 3),
      F1 = round(eval$f1, 3),
      Lead = round(ifelse(is.na(eval$lead), 0, eval$lead), 1),
      TP = eval$tp, FP = eval$fp, FN = eval$fn,
      stringsAsFactors = FALSE
    ))

    cat(sprintf("  %s: RMSE=%.5f, F1=%.3f, Prec=%.3f, Rec=%.3f, Lead=%.1f\n",
                model_name, rmse, eval$f1, eval$prec, eval$rec,
                ifelse(is.na(eval$lead), 0, eval$lead)))
  }
}

# =====================================================================
# 4. SUMMARY TABLE
# =====================================================================
cat("\n================================================================\n")
cat("SUMMARY (averaged across commodities)\n")
cat("================================================================\n\n")

summary_table <- results_all %>%
  group_by(Model) %>%
  summarise(
    Avg_RMSE = round(mean(RMSE), 5),
    Avg_MAE = round(mean(MAE), 5),
    Avg_Precision = round(mean(Precision), 3),
    Avg_Recall = round(mean(Recall), 3),
    Avg_F1 = round(mean(F1), 3),
    Avg_Lead = round(mean(Lead), 1),
    .groups = "drop"
  )

print(summary_table)

# =====================================================================
# 5. SAVE RESULTS
# =====================================================================
cat("\n--- Saving results ---\n")

write.csv(results_all, file.path(OUTPUT_DIR, "table_ffnn_results.csv"),
          row.names = FALSE)

write.csv(summary_table, file.path(OUTPUT_DIR, "table_ffnn_summary.csv"),
          row.names = FALSE)

cat("\nOutput files saved to:", OUTPUT_DIR, "\n")
cat("================================================================\n")
