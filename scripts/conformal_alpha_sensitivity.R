########################################################################
# conformal_alpha_sensitivity.R — Test alpha adjustment multipliers
#
# Tests alpha_adj = alpha x m for m in {0.5, 0.6, 0.7, 0.8, 0.9, 1.0}
# to justify the choice of 0.7 or find optimal multiplier
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

suppressPackageStartupMessages({
  library(xgboost)
})

TRAIN_WIN   <- 504
REFIT_EVERY <- 126

cat("================================================================\n")
cat("CONFORMAL alpha ADJUSTMENT SENSITIVITY\n")
cat("================================================================\n\n")

dat <- load_and_prepare_data()
multipliers <- c(0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
alpha_base <- 0.05

results <- list()

for (comm in COMMS) {
  cat(sprintf("\n--- %s ---\n", comm))

  # Extract commodity-specific columns from wide-format dat
  ret_col   <- paste0("ret_", comm)
  break_col <- paste0("break_", comm)

  dates   <- as.Date(dat$Date)
  returns <- dat[[ret_col]]
  breaks  <- dat[[break_col]]
  n       <- length(returns)

  # Walk-forward XGB-Base
  X_all <- build_lag_matrix(returns, N_LAGS)
  y_all <- returns[(N_LAGS + 1):n]

  all_actuals <- numeric(0)
  all_preds <- numeric(0)
  all_breaks <- logical(0)
  all_cal_scores <- list()  # calibration scores per window

  start_idx <- TRAIN_WIN + 1
  refit_points <- seq(start_idx, n - 1, by = REFIT_EVERY)

  for (rp_i in seq_along(refit_points)) {
    rp <- refit_points[rp_i]
    end_test <- if (rp_i < length(refit_points)) refit_points[rp_i + 1] - 1 else n

    train_start <- max(1, rp - TRAIN_WIN)
    train_end <- rp - 1

    # Split training into proper (80%) + calibration (20%)
    train_idx <- (train_start):(train_end - N_LAGS)
    valid_train <- train_idx[train_idx >= 1 & train_idx <= length(y_all)]
    if (length(valid_train) < 50) next

    # Remove rows with NA in X or y
    train_complete <- complete.cases(X_all[valid_train, , drop = FALSE],
                                      y_all[valid_train])
    valid_train <- valid_train[train_complete]
    if (length(valid_train) < 50) next

    split_pt <- floor(length(valid_train) * 0.8)
    proper_idx <- valid_train[1:split_pt]
    cal_idx <- valid_train[(split_pt + 1):length(valid_train)]

    test_idx <- (rp - N_LAGS):(end_test - N_LAGS)
    valid_test <- test_idx[test_idx >= 1 & test_idx <= length(y_all)]
    if (length(valid_test) == 0) next

    # Train on proper
    dtrain <- xgb.DMatrix(data = X_all[proper_idx, , drop = FALSE],
                          label = y_all[proper_idx])
    params <- list(objective = "reg:squarederror",
                   max_depth = 4, eta = 0.05, subsample = 0.8,
                   nthread = 1, verbosity = 0)
    model <- xgb.train(params, dtrain, nrounds = 200, verbose = 0)

    # Calibration scores
    dcal <- xgb.DMatrix(data = X_all[cal_idx, , drop = FALSE])
    cal_preds <- predict(model, dcal)
    cal_scores <- abs(y_all[cal_idx] - cal_preds)

    # Test predictions
    dtest <- xgb.DMatrix(data = X_all[valid_test, , drop = FALSE])
    test_preds <- predict(model, dtest)

    actual_idx <- valid_test + N_LAGS
    actual_idx <- actual_idx[actual_idx <= n]
    test_preds <- test_preds[1:length(actual_idx)]

    all_actuals <- c(all_actuals, returns[actual_idx])
    all_preds <- c(all_preds, test_preds)
    # Use the break column from the wide-format dat (break_Corn, break_Wheat, etc.)
    all_breaks <- c(all_breaks, breaks[actual_idx])
    all_cal_scores[[length(all_cal_scores) + 1]] <- cal_scores
  }

  if (length(all_preds) == 0) {
    cat(sprintf("  %s: No predictions generated, skipping\n", comm))
    next
  }

  # Pool all calibration scores
  pooled_cal <- unlist(all_cal_scores)
  test_scores <- abs(all_actuals - all_preds)
  n_test <- length(all_actuals)

  for (m in multipliers) {
    alpha_adj <- alpha_base * m

    # Conformal quantile
    q_level <- ceiling((1 - alpha_adj) * (length(pooled_cal) + 1)) / length(pooled_cal)
    q_level <- min(q_level, 1.0)
    threshold <- quantile(pooled_cal, q_level, na.rm = TRUE)

    # Detection
    detected <- test_scores > threshold

    # Coverage
    coverage <- 1 - mean(detected, na.rm = TRUE)

    # Evaluate breaks
    # evaluate_breaks() returns: prec, rec, f1, lead (NOT precision, recall, lead_time)
    eval_result <- evaluate_breaks(detected, all_breaks, tol = 5)

    results[[length(results) + 1]] <- data.frame(
      Commodity = comm,
      Multiplier = m,
      Alpha_adj = round(alpha_adj, 4),
      Coverage = round(coverage, 4),
      Precision = round(eval_result$prec, 3),
      Recall = round(eval_result$rec, 3),
      F1 = round(eval_result$f1, 3),
      Lead = round(ifelse(is.na(eval_result$lead), 0, eval_result$lead), 1),
      stringsAsFactors = FALSE
    )

    if (m %in% c(0.5, 0.7, 0.9, 1.0)) {
      cat(sprintf("  m=%.2f (alpha_adj=%.3f): Cov=%.3f F1=%.3f P=%.3f R=%.3f\n",
                  m, alpha_adj, coverage, eval_result$f1,
                  eval_result$prec, eval_result$rec))
    }
  }
}

# =====================================================================
# SUMMARY
# =====================================================================

results_df <- do.call(rbind, results)

summary_df <- aggregate(
  cbind(Coverage, Precision, Recall, F1, Lead) ~ Multiplier + Alpha_adj,
  data = results_df, FUN = mean
)
summary_df <- summary_df[order(summary_df$Multiplier), ]
summary_df[, 3:7] <- round(summary_df[, 3:7], 3)

cat("\n\n=== SUMMARY (averaged across commodities) ===\n")
print(summary_df)

# Find smallest multiplier achieving >= 0.95 coverage
valid <- summary_df[summary_df$Coverage >= 0.950, ]
if (nrow(valid) > 0) {
  best <- valid[which.max(valid$F1), ]
  cat(sprintf("\nOptimal multiplier for >=95%% coverage: m=%.2f (alpha_adj=%.3f)\n",
              best$Multiplier, best$Alpha_adj))
  cat(sprintf("  Coverage=%.3f, F1=%.3f\n", best$Coverage, best$F1))
}

write.csv(results_df, file.path(OUTPUT_DIR, "table_alpha_sensitivity.csv"),
          row.names = FALSE)
write.csv(summary_df, file.path(OUTPUT_DIR, "table_alpha_sensitivity_summary.csv"),
          row.names = FALSE)

cat("\n================================================================\n")
cat("alpha SENSITIVITY ANALYSIS COMPLETE\n")
cat("================================================================\n")
