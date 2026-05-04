########################################################################
# robustness_analysis.R — Robustness Checks for Commodity Regime Paper
#
# Four robustness analyses:
#   A. Variable training windows (252, 504, 756 days)
#   B. Embargo/purge gap (0, 5, 10 days)
#   C. Multiple forecast horizons (h = 1, 5, 22 days)
#   D. Blocked time-series CV with 95% confidence intervals
#
# Sources utils.R for shared functions.
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

cat("================================================================\n")
cat("ROBUSTNESS ANALYSIS\n")
cat("================================================================\n\n")

# =====================================================================
# 1. LOAD DATA
# =====================================================================
dt <- load_and_prepare_data()
n_total <- nrow(dt)

# =====================================================================
# HELPER: Walk-forward evaluation for a given configuration
# =====================================================================
# Returns data.frame with RMSE, F1, etc. for one (commodity, variant) pair
run_walk_forward <- function(returns, breaks, roll_vol, dates,
                             train_win = 504, refit_every = 126,
                             embargo = 0, horizon = 1,
                             variant = "RA-XGB-Full") {
  n <- length(returns)
  refit_points <- seq(train_win, n - horizon, by = refit_every)
  preds <- rep(NA_real_, n)

  for (ri in seq_along(refit_points)) {
    fp <- refit_points[ri]
    train_start <- max(1, fp - train_win + 1)
    train_end   <- fp
    test_start  <- fp + embargo + 1
    test_end    <- min(fp + refit_every + embargo, n - horizon + 1)

    if (test_start > (n - horizon + 1)) break
    if (test_end < test_start) next

    full_window <- train_start:min(test_end + horizon - 1, n)
    full_ret    <- returns[full_window]
    n_train     <- train_end - train_start + 1

    # Fit RS models (expanding, causal)
    probs_hmm   <- fit_hmm_probs(full_ret)
    probs_msar  <- fit_msar_probs(full_ret)
    vol_msgarch <- fit_msgarch_vol(full_ret)

    p_hmm_tr  <- probs_hmm[1:n_train]
    p_msar_tr <- probs_msar[1:n_train]
    v_msg_tr  <- vol_msgarch[1:n_train]
    rv_tr     <- roll_vol[train_start:train_end]

    train_ret <- returns[train_start:train_end]

    # Build target: for horizon > 1, use direct forecasting
    if (horizon == 1) {
      y_train <- train_ret
    } else {
      # target = r_{t+h}: return h days ahead
      y_train <- rep(NA_real_, n_train)
      for (t in 1:(n_train - horizon)) {
        future_idx <- train_start + t - 1 + horizon
        if (future_idx <= n) y_train[t] <- returns[future_idx]
      }
    }

    lag_train <- build_lag_matrix(train_ret)

    # Build features based on variant
    X_tr <- switch(variant,
      "RA-XGB-Full" = cbind(lag_train, P_HMM = p_hmm_tr,
                            P_MSAR = p_msar_tr,
                            Vol_MSG = v_msg_tr, RVol = rv_tr),
      "XGB-Base"    = lag_train
    )

    valid <- complete.cases(X_tr, y_train)
    if (sum(valid) < 50) next

    dtrain <- xgb.DMatrix(data = X_tr[valid, , drop = FALSE],
                          label = y_train[valid])
    xgb_params <- default_xgb_params()
    xgb_fit <- tryCatch(
      xgb.train(xgb_params, dtrain, nrounds = 200, verbose = 0),
      error = function(e) NULL)
    if (is.null(xgb_fit)) next

    # RS probs for test range
    n_test_range <- test_end - test_start + 1
    offset_in_full <- function(abs_idx) abs_idx - train_start + 1

    for (t_abs in test_start:test_end) {
      test_lags <- numeric(N_LAGS)
      for (l in 1:N_LAGS) {
        if ((t_abs - l) >= 1) test_lags[l] <- returns[t_abs - l]
      }

      oif <- offset_in_full(t_abs)
      if (variant == "RA-XGB-Full") {
        test_feat <- c(test_lags,
                       ifelse(oif <= length(probs_hmm) && !is.na(probs_hmm[oif]),
                              probs_hmm[oif], 0.5),
                       ifelse(oif <= length(probs_msar) && !is.na(probs_msar[oif]),
                              probs_msar[oif], 0.5),
                       ifelse(oif <= length(vol_msgarch) && !is.na(vol_msgarch[oif]),
                              vol_msgarch[oif], sd(train_ret)),
                       ifelse(!is.na(roll_vol[t_abs]), roll_vol[t_abs],
                              sd(train_ret)))
      } else {
        test_feat <- test_lags
      }

      pred <- tryCatch(
        predict(xgb_fit, matrix(test_feat, nrow = 1)),
        error = function(e) mean(train_ret))

      # Store at t+h position for horizon forecasting
      target_idx <- t_abs + horizon - 1
      if (target_idx <= n) preds[target_idx] <- pred
    }
  }

  # Evaluate
  eval_start <- train_win + embargo + horizon
  if (eval_start > n) return(NULL)
  eval_idx <- eval_start:n
  act <- returns[eval_idx]
  prd <- preds[eval_idx]
  brk <- breaks[eval_idx]
  valid <- !is.na(prd) & !is.na(act)
  if (sum(valid) < 30) return(NULL)

  act_v <- act[valid]; prd_v <- prd[valid]; brk_v <- brk[valid]
  rmse_val <- sqrt(mean((act_v - prd_v)^2))
  mae_val  <- mean(abs(act_v - prd_v))

  # Break detection (residual-based)
  rsd_t <- rollapply(act_v, min(63, length(act_v)), sd, fill = NA,
                     align = "right")
  resid <- abs(act_v - prd_v)
  pred_brk <- !is.na(rsd_t) & resid > 2.5 * rsd_t
  pred_brk[is.na(pred_brk)] <- FALSE
  ev <- evaluate_breaks(pred_brk, brk_v)

  data.frame(RMSE = rmse_val, MAE = mae_val,
             Precision = ev$prec, Recall = ev$rec,
             F1 = ev$f1, Lead = ev$lead, N = sum(valid))
}

# =====================================================================
# A. VARIABLE TRAINING WINDOWS
# =====================================================================
cat("================================================================\n")
cat("A. VARIABLE TRAINING WINDOWS\n")
cat("================================================================\n\n")

TRAIN_WINS <- c(252, 504, 756)
VARIANTS_ROB <- c("RA-XGB-Full", "XGB-Base")

results_windows <- data.frame()

for (com in COMMS) {
  cat("  Commodity:", com, "\n")
  ret <- dt[[paste0("ret_", com)]]
  brk <- dt[[paste0("break_", com)]]
  rv  <- rollapply(ret, 63, sd, fill = NA, align = "right")

  for (tw in TRAIN_WINS) {
    for (vn in VARIANTS_ROB) {
      cat(sprintf("    Window=%d, Variant=%s ... ", tw, vn))
      flush.console()
      res <- tryCatch(
        run_walk_forward(ret, brk, rv, dt$Date,
                         train_win = tw, variant = vn),
        error = function(e) { cat("ERROR\n"); NULL })
      if (!is.null(res)) {
        cat(sprintf("RMSE=%.5f F1=%.3f\n", res$RMSE, res$F1))
        results_windows <- rbind(results_windows, data.frame(
          Commodity = com, Variant = vn, Train_Window = tw,
          RMSE = round(res$RMSE, 6), MAE = round(res$MAE, 6),
          Precision = round(res$Precision, 3),
          Recall = round(res$Recall, 3),
          F1 = round(res$F1, 3), Lead = round(res$Lead, 1),
          stringsAsFactors = FALSE))
      }
    }
  }
}

write.csv(results_windows,
          file.path(OUTPUT_DIR, "table_robustness_windows.csv"),
          row.names = FALSE)
cat("\nSaved: table_robustness_windows.csv\n")

# Summary
if (nrow(results_windows) > 0) {
  win_summary <- results_windows %>%
    group_by(Variant, Train_Window) %>%
    summarise(Avg_RMSE = round(mean(RMSE), 6),
              Avg_F1 = round(mean(F1), 3), .groups = "drop")
  cat("\nWindow sensitivity summary:\n")
  print(win_summary)

  p_win <- ggplot(win_summary,
                  aes(x = factor(Train_Window), y = Avg_RMSE,
                      fill = Variant, group = Variant)) +
    geom_bar(stat = "identity", position = position_dodge(width = 0.7),
             alpha = 0.85, width = 0.6) +
    geom_text(aes(label = sprintf("%.5f", Avg_RMSE)),
              position = position_dodge(width = 0.7),
              vjust = -0.5, size = 3) +
    scale_fill_manual(values = c("RA-XGB-Full" = "#E74C3C",
                                  "XGB-Base" = "#95A5A6")) +
    labs(title = "Robustness: Training Window Sensitivity",
         subtitle = "Average RMSE across commodities",
         x = "Training Window (days)", y = "Average RMSE") +
    theme_minimal(base_size = 12) +
    theme(plot.title = element_text(face = "bold"), legend.position = "top")
  ggsave(file.path(OUTPUT_DIR, "fig_robustness_windows.png"), p_win,
         width = 9, height = 6, dpi = 300)
}

# =====================================================================
# B. EMBARGO/PURGE GAP
# =====================================================================
cat("\n================================================================\n")
cat("B. EMBARGO/PURGE GAP\n")
cat("================================================================\n\n")

GAP_VALS <- c(0, 5, 10)
results_embargo <- data.frame()

for (com in COMMS) {
  cat("  Commodity:", com, "\n")
  ret <- dt[[paste0("ret_", com)]]
  brk <- dt[[paste0("break_", com)]]
  rv  <- rollapply(ret, 63, sd, fill = NA, align = "right")

  for (gap in GAP_VALS) {
    for (vn in VARIANTS_ROB) {
      cat(sprintf("    Gap=%d, Variant=%s ... ", gap, vn))
      flush.console()
      res <- tryCatch(
        run_walk_forward(ret, brk, rv, dt$Date,
                         embargo = gap, variant = vn),
        error = function(e) { cat("ERROR\n"); NULL })
      if (!is.null(res)) {
        cat(sprintf("RMSE=%.5f F1=%.3f\n", res$RMSE, res$F1))
        results_embargo <- rbind(results_embargo, data.frame(
          Commodity = com, Variant = vn, Embargo = gap,
          RMSE = round(res$RMSE, 6), MAE = round(res$MAE, 6),
          Precision = round(res$Precision, 3),
          Recall = round(res$Recall, 3),
          F1 = round(res$F1, 3), Lead = round(res$Lead, 1),
          stringsAsFactors = FALSE))
      }
    }
  }
}

write.csv(results_embargo,
          file.path(OUTPUT_DIR, "table_robustness_embargo.csv"),
          row.names = FALSE)
cat("\nSaved: table_robustness_embargo.csv\n")

if (nrow(results_embargo) > 0) {
  emb_summary <- results_embargo %>%
    group_by(Variant, Embargo) %>%
    summarise(Avg_RMSE = round(mean(RMSE), 6),
              Avg_F1 = round(mean(F1), 3), .groups = "drop")
  cat("\nEmbargo sensitivity summary:\n")
  print(emb_summary)

  p_emb <- ggplot(emb_summary,
                  aes(x = factor(Embargo), y = Avg_RMSE,
                      fill = Variant, group = Variant)) +
    geom_bar(stat = "identity", position = position_dodge(width = 0.7),
             alpha = 0.85, width = 0.6) +
    geom_text(aes(label = sprintf("%.5f", Avg_RMSE)),
              position = position_dodge(width = 0.7),
              vjust = -0.5, size = 3) +
    scale_fill_manual(values = c("RA-XGB-Full" = "#E74C3C",
                                  "XGB-Base" = "#95A5A6")) +
    labs(title = "Robustness: Embargo/Purge Gap Sensitivity",
         subtitle = "Average RMSE across commodities",
         x = "Embargo Gap (days)", y = "Average RMSE") +
    theme_minimal(base_size = 12) +
    theme(plot.title = element_text(face = "bold"), legend.position = "top")
  ggsave(file.path(OUTPUT_DIR, "fig_robustness_embargo.png"), p_emb,
         width = 9, height = 6, dpi = 300)
}

# =====================================================================
# C. MULTIPLE FORECAST HORIZONS
# =====================================================================
cat("\n================================================================\n")
cat("C. MULTIPLE FORECAST HORIZONS\n")
cat("================================================================\n\n")

HORIZONS <- c(1, 5, 22)
results_horizons <- data.frame()

for (com in COMMS) {
  cat("  Commodity:", com, "\n")
  ret <- dt[[paste0("ret_", com)]]
  brk <- dt[[paste0("break_", com)]]
  rv  <- rollapply(ret, 63, sd, fill = NA, align = "right")

  for (h in HORIZONS) {
    for (vn in VARIANTS_ROB) {
      cat(sprintf("    h=%d, Variant=%s ... ", h, vn))
      flush.console()
      res <- tryCatch(
        run_walk_forward(ret, brk, rv, dt$Date,
                         horizon = h, variant = vn),
        error = function(e) { cat("ERROR\n"); NULL })
      if (!is.null(res)) {
        cat(sprintf("RMSE=%.5f F1=%.3f\n", res$RMSE, res$F1))
        results_horizons <- rbind(results_horizons, data.frame(
          Commodity = com, Variant = vn, Horizon = h,
          RMSE = round(res$RMSE, 6), MAE = round(res$MAE, 6),
          Precision = round(res$Precision, 3),
          Recall = round(res$Recall, 3),
          F1 = round(res$F1, 3), Lead = round(res$Lead, 1),
          stringsAsFactors = FALSE))
      }
    }
  }
}

write.csv(results_horizons,
          file.path(OUTPUT_DIR, "table_robustness_horizons.csv"),
          row.names = FALSE)
cat("\nSaved: table_robustness_horizons.csv\n")

if (nrow(results_horizons) > 0) {
  hor_summary <- results_horizons %>%
    group_by(Variant, Horizon) %>%
    summarise(Avg_RMSE = round(mean(RMSE), 6),
              Avg_F1 = round(mean(F1), 3), .groups = "drop")
  cat("\nHorizon sensitivity summary:\n")
  print(hor_summary)

  p_hor <- ggplot(hor_summary,
                  aes(x = factor(Horizon), y = Avg_RMSE,
                      fill = Variant, group = Variant)) +
    geom_bar(stat = "identity", position = position_dodge(width = 0.7),
             alpha = 0.85, width = 0.6) +
    geom_text(aes(label = sprintf("%.5f", Avg_RMSE)),
              position = position_dodge(width = 0.7),
              vjust = -0.5, size = 3) +
    scale_fill_manual(values = c("RA-XGB-Full" = "#E74C3C",
                                  "XGB-Base" = "#95A5A6")) +
    labs(title = "Robustness: Forecast Horizon Sensitivity",
         subtitle = "Average RMSE (direct forecasting) across commodities",
         x = "Forecast Horizon h (days)", y = "Average RMSE") +
    theme_minimal(base_size = 12) +
    theme(plot.title = element_text(face = "bold"), legend.position = "top")
  ggsave(file.path(OUTPUT_DIR, "fig_robustness_horizons.png"), p_hor,
         width = 9, height = 6, dpi = 300)
}

# =====================================================================
# D. BLOCKED TIME-SERIES CV WITH CONFIDENCE INTERVALS
# =====================================================================
cat("\n================================================================\n")
cat("D. BLOCKED TIME-SERIES CV\n")
cat("================================================================\n\n")

K_FOLDS <- 5
results_blocked_cv <- data.frame()

for (com in COMMS) {
  cat("  Commodity:", com, "\n")
  ret <- dt[[paste0("ret_", com)]]
  brk <- dt[[paste0("break_", com)]]
  rv  <- rollapply(ret, 63, sd, fill = NA, align = "right")

  # Create K non-overlapping chronological blocks
  block_size <- floor(n_total / K_FOLDS)
  blocks <- list()
  for (k in 1:K_FOLDS) {
    start_k <- (k - 1) * block_size + 1
    end_k   <- ifelse(k == K_FOLDS, n_total, k * block_size)
    blocks[[k]] <- c(start_k, end_k)
  }

  for (vn in VARIANTS_ROB) {
    cat(sprintf("    Variant=%s, %d-fold blocked CV ... ", vn, K_FOLDS))
    flush.console()

    fold_rmse <- c()
    fold_mae  <- c()
    fold_f1   <- c()
    fold_prec <- c()
    fold_rec  <- c()

    for (k in 2:K_FOLDS) {
      # Train on all blocks before k, test on block k
      train_end_k   <- blocks[[k - 1]][2]
      test_start_k  <- blocks[[k]][1]
      test_end_k    <- blocks[[k]][2]

      # Ensure enough training data
      train_ret <- ret[1:train_end_k]
      n_tr_k    <- length(train_ret)
      if (n_tr_k < 252) next

      # Fit RS on training data
      p_hmm_k  <- fit_hmm_probs(train_ret)
      p_msar_k <- fit_msar_probs(train_ret)
      v_msg_k  <- fit_msgarch_vol(train_ret)
      rv_k     <- rv[1:train_end_k]

      lag_k <- build_lag_matrix(train_ret)
      y_k   <- train_ret

      X_k <- switch(vn,
        "RA-XGB-Full" = cbind(lag_k, P_HMM = p_hmm_k,
                              P_MSAR = p_msar_k,
                              Vol_MSG = v_msg_k, RVol = rv_k),
        "XGB-Base"    = lag_k
      )

      valid_k <- complete.cases(X_k, y_k)
      if (sum(valid_k) < 50) next

      dtrain_k <- xgb.DMatrix(data = X_k[valid_k, , drop = FALSE],
                               label = y_k[valid_k])
      xgb_params <- default_xgb_params()
      xgb_fit_k <- tryCatch(
        xgb.train(xgb_params, dtrain_k, nrounds = 200, verbose = 0),
        error = function(e) NULL)
      if (is.null(xgb_fit_k)) next

      # Also fit RS on expanded window for test regime probs
      full_ret_k <- ret[1:test_end_k]
      p_hmm_full_k  <- fit_hmm_probs(full_ret_k)
      p_msar_full_k <- fit_msar_probs(full_ret_k)
      v_msg_full_k  <- fit_msgarch_vol(full_ret_k)

      # Predict on test block
      preds_k <- rep(NA_real_, test_end_k - test_start_k + 1)
      for (t_abs in test_start_k:test_end_k) {
        j <- t_abs - test_start_k + 1
        test_lags <- numeric(N_LAGS)
        for (l in 1:N_LAGS) {
          if ((t_abs - l) >= 1) test_lags[l] <- ret[t_abs - l]
        }

        if (vn == "RA-XGB-Full") {
          test_feat <- c(test_lags,
                         ifelse(t_abs <= length(p_hmm_full_k) && !is.na(p_hmm_full_k[t_abs]),
                                p_hmm_full_k[t_abs], 0.5),
                         ifelse(t_abs <= length(p_msar_full_k) && !is.na(p_msar_full_k[t_abs]),
                                p_msar_full_k[t_abs], 0.5),
                         ifelse(t_abs <= length(v_msg_full_k) && !is.na(v_msg_full_k[t_abs]),
                                v_msg_full_k[t_abs], sd(train_ret)),
                         ifelse(!is.na(rv[t_abs]), rv[t_abs], sd(train_ret)))
        } else {
          test_feat <- test_lags
        }

        preds_k[j] <- tryCatch(
          predict(xgb_fit_k, matrix(test_feat, nrow = 1)),
          error = function(e) mean(train_ret))
      }

      # Evaluate fold
      act_k <- ret[test_start_k:test_end_k]
      brk_k <- brk[test_start_k:test_end_k]
      valid_fold <- !is.na(preds_k) & !is.na(act_k)

      if (sum(valid_fold) < 30) next

      act_f <- act_k[valid_fold]
      prd_f <- preds_k[valid_fold]
      brk_f <- brk_k[valid_fold]

      fold_rmse <- c(fold_rmse, sqrt(mean((act_f - prd_f)^2)))
      fold_mae  <- c(fold_mae, mean(abs(act_f - prd_f)))

      # Break detection
      rsd_f <- rollapply(act_f, min(63, length(act_f)), sd,
                         fill = NA, align = "right")
      resid_f <- abs(act_f - prd_f)
      pred_brk_f <- !is.na(rsd_f) & resid_f > 2.5 * rsd_f
      pred_brk_f[is.na(pred_brk_f)] <- FALSE
      ev_f <- evaluate_breaks(pred_brk_f, brk_f)

      fold_f1   <- c(fold_f1, ev_f$f1)
      fold_prec <- c(fold_prec, ev_f$prec)
      fold_rec  <- c(fold_rec, ev_f$rec)
    }

    if (length(fold_rmse) >= 2) {
      k_eff <- length(fold_rmse)
      t_crit <- qt(0.975, df = k_eff - 1)

      rmse_mean <- mean(fold_rmse)
      rmse_sd   <- sd(fold_rmse)
      rmse_ci   <- t_crit * rmse_sd / sqrt(k_eff)

      f1_mean <- mean(fold_f1)
      f1_sd   <- sd(fold_f1)
      f1_ci   <- t_crit * f1_sd / sqrt(k_eff)

      prec_mean <- mean(fold_prec)
      rec_mean  <- mean(fold_rec)

      cat(sprintf("RMSE=%.5f +/- %.5f, F1=%.3f +/- %.3f\n",
                  rmse_mean, rmse_ci, f1_mean, f1_ci))

      results_blocked_cv <- rbind(results_blocked_cv, data.frame(
        Commodity = com, Variant = vn, K = k_eff,
        RMSE_Mean = round(rmse_mean, 6), RMSE_SD = round(rmse_sd, 6),
        RMSE_CI95 = round(rmse_ci, 6),
        MAE_Mean = round(mean(fold_mae), 6),
        Precision_Mean = round(prec_mean, 3),
        Recall_Mean = round(rec_mean, 3),
        F1_Mean = round(f1_mean, 3), F1_SD = round(f1_sd, 3),
        F1_CI95 = round(f1_ci, 3),
        stringsAsFactors = FALSE))
    } else {
      cat("INSUFFICIENT FOLDS\n")
    }
  }
}

write.csv(results_blocked_cv,
          file.path(OUTPUT_DIR, "table_robustness_blocked_cv.csv"),
          row.names = FALSE)
cat("\nSaved: table_robustness_blocked_cv.csv\n")

if (nrow(results_blocked_cv) > 0) {
  cat("\nBlocked CV summary:\n")
  print(results_blocked_cv)

  # Plot with error bars
  p_cv <- ggplot(results_blocked_cv,
                 aes(x = Commodity, y = RMSE_Mean,
                     fill = Variant, group = Variant)) +
    geom_bar(stat = "identity", position = position_dodge(width = 0.7),
             alpha = 0.85, width = 0.6) +
    geom_errorbar(aes(ymin = RMSE_Mean - RMSE_CI95,
                      ymax = RMSE_Mean + RMSE_CI95),
                  position = position_dodge(width = 0.7),
                  width = 0.2) +
    scale_fill_manual(values = c("RA-XGB-Full" = "#E74C3C",
                                  "XGB-Base" = "#95A5A6")) +
    labs(title = "Blocked Time-Series CV: RMSE with 95% CI",
         subtitle = sprintf("%d-fold non-overlapping chronological blocks",
                            K_FOLDS),
         x = NULL, y = "RMSE (mean +/- 95% CI)") +
    theme_minimal(base_size = 12) +
    theme(plot.title = element_text(face = "bold"), legend.position = "top")
  ggsave(file.path(OUTPUT_DIR, "fig_robustness_blocked_cv.png"), p_cv,
         width = 9, height = 6, dpi = 300)
}

# =====================================================================
# FINAL SUMMARY
# =====================================================================
cat("\n================================================================\n")
cat("ROBUSTNESS ANALYSIS COMPLETE\n")
cat("================================================================\n")
cat("Output files:\n")
cat("  - table_robustness_windows.csv\n")
cat("  - table_robustness_embargo.csv\n")
cat("  - table_robustness_horizons.csv\n")
cat("  - table_robustness_blocked_cv.csv\n")
cat("  - fig_robustness_windows.png\n")
cat("  - fig_robustness_embargo.png\n")
cat("  - fig_robustness_horizons.png\n")
cat("  - fig_robustness_blocked_cv.png\n")
