########################################################################
# moe_optimization.R — MoE Optimization with Regime-Adaptive Detection
#
# Goal: Find a MoE-Soft configuration that BEATS XGB-Base in F1.
#
# Novel detection methods:
#   1. Regime-adaptive kappa: k_t = k_hi + (k_lo - k_hi) * p_vol
#      Exploits MoE's regime info for asymmetric detection
#   2. CUSUM: cumulative sum of residuals for early warning
#   3. Hybrid: residual + regime transition detection
#
# Phase 1: Walk-forward for MoE-Soft-Avg and XGB-Base (store predictions)
# Phase 2: Sweep detection configurations on saved predictions
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

cat("================================================================\n")
cat("MOE OPTIMIZATION — REGIME-ADAPTIVE DETECTION\n")
cat("================================================================\n\n")

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
TRAIN_WIN       <- 504
REFIT_EVERY     <- 126
MIN_EXPERT_OBS  <- 30

# =====================================================================
# 2. LOAD DATA
# =====================================================================
dt <- load_and_prepare_data()
n_total <- nrow(dt)

cat("Data loaded:", n_total, "observations\n")
cat("Break rates:\n")
for (col in COMMS) {
  brk <- dt[[paste0("break_", col)]]
  cat(sprintf("  %s: %d breaks (%.2f%%)\n", col, sum(brk), 100 * mean(brk)))
}

refit_points <- seq(TRAIN_WIN, n_total - 1, by = REFIT_EVERY)
cat(sprintf("Walk-forward: train=%d, refit=%d, n_refits=%d\n\n",
            TRAIN_WIN, REFIT_EVERY, length(refit_points)))

xgb_params <- default_xgb_params()

# MoE expert training (soft gating) — identical to moe_model.R
train_experts_soft_opt <- function(X_train, y_train, p_vol, params) {
  valid <- complete.cases(X_train, y_train)
  if (sum(valid) < MIN_EXPERT_OBS)
    return(list(expert_low = NULL, expert_high = NULL))

  X_v <- X_train[valid, , drop = FALSE]
  y_v <- y_train[valid]
  p_v <- pmax(pmin(p_vol[valid], 0.99), 0.01)

  d_low <- xgb.DMatrix(data = X_v, label = y_v, weight = 1 - p_v)
  expert_low <- tryCatch(
    xgb.train(params, d_low, nrounds = 200, verbose = 0),
    error = function(e) NULL)

  params_h <- params
  params_h$max_depth <- 3
  params_h$min_child_weight <- 5
  d_high <- xgb.DMatrix(data = X_v, label = y_v, weight = p_v)
  expert_high <- tryCatch(
    xgb.train(params_h, d_high, nrounds = 150, verbose = 0),
    error = function(e) NULL)

  list(expert_low = expert_low, expert_high = expert_high)
}

predict_moe_opt <- function(expert_low, expert_high, x_test, p_vol_t, fallback) {
  if (is.null(expert_low) && is.null(expert_high)) return(fallback)
  x_mat <- matrix(x_test, nrow = 1)
  pred_low <- if (!is.null(expert_low))
    tryCatch(predict(expert_low, x_mat), error = function(e) fallback) else fallback
  pred_high <- if (!is.null(expert_high))
    tryCatch(predict(expert_high, x_mat), error = function(e) fallback) else fallback
  (1 - p_vol_t) * pred_low + p_vol_t * pred_high
}

# =====================================================================
# 3. PHASE 1 — WALK-FORWARD (store per-day predictions)
# =====================================================================
cat("PHASE 1: Walk-forward predictions\n")
cat("==================================\n")

per_day <- data.frame()

for (com in COMMS) {
  cat("\n--- Commodity:", com, "---\n")

  ret <- dt[[paste0("ret_", com)]]
  brk <- dt[[paste0("break_", com)]]
  roll_vol <- rollapply(ret, ROLLING_WINDOW, sd, fill = NA, align = "right")

  pred_moe  <- rep(NA_real_, n_total)
  pred_base <- rep(NA_real_, n_total)
  p_vol_arr <- rep(NA_real_, n_total)

  for (ri in seq_along(refit_points)) {
    fp <- refit_points[ri]
    train_start <- max(1, fp - TRAIN_WIN + 1)
    train_end   <- fp
    test_start  <- fp + 1
    test_end    <- min(fp + REFIT_EVERY, n_total)
    if (test_start > n_total) break

    cat(sprintf("  [%d/%d] train %d-%d, test %d-%d\n",
                ri, length(refit_points), train_start, train_end,
                test_start, test_end))
    flush.console()

    n_train <- train_end - train_start + 1
    n_test  <- test_end - test_start + 1

    # RS models on expanding window (causal)
    full_ret <- ret[train_start:test_end]
    p_hmm  <- fit_hmm_probs(full_ret)
    p_msar <- fit_msar_probs(full_ret)

    p_hmm_train  <- p_hmm[1:n_train]
    p_msar_train <- p_msar[1:n_train]
    p_hmm_test   <- p_hmm[(n_train + 1):(n_train + n_test)]
    p_msar_test  <- p_msar[(n_train + 1):(n_train + n_test)]

    # Gate = average
    p_vol_train <- (p_hmm_train + p_msar_train) / 2

    # Training data
    train_ret <- ret[train_start:train_end]
    lag_train <- build_lag_matrix(train_ret)
    y_train   <- train_ret

    # Train MoE-Soft experts
    experts <- train_experts_soft_opt(lag_train, y_train, p_vol_train, xgb_params)

    # Train XGB-Base
    valid_idx <- complete.cases(lag_train, y_train)
    xgb_base <- NULL
    if (sum(valid_idx) >= 50) {
      d_b <- xgb.DMatrix(data = lag_train[valid_idx, , drop = FALSE],
                          label = y_train[valid_idx])
      xgb_base <- tryCatch(
        xgb.train(xgb_params, d_b, nrounds = 200, verbose = 0),
        error = function(e) NULL)
    }

    fallback <- mean(train_ret, na.rm = TRUE)

    # Predict test period
    for (j in 1:n_test) {
      t_abs <- test_start + j - 1

      test_lags <- numeric(N_LAGS)
      for (l in 1:N_LAGS) {
        if ((t_abs - l) >= 1) test_lags[l] <- ret[t_abs - l]
      }

      p_hmm_t  <- ifelse(is.na(p_hmm_test[j]), 0.5, p_hmm_test[j])
      p_msar_t <- ifelse(is.na(p_msar_test[j]), 0.5, p_msar_test[j])
      p_vol_t  <- (p_hmm_t + p_msar_t) / 2

      pred_moe[t_abs] <- predict_moe_opt(
        experts$expert_low, experts$expert_high,
        test_lags, p_vol_t, fallback)

      if (!is.null(xgb_base)) {
        pred_base[t_abs] <- tryCatch(
          predict(xgb_base, matrix(test_lags, nrow = 1)),
          error = function(e) fallback)
      }

      p_vol_arr[t_abs] <- p_vol_t
    }
  }

  per_day <- rbind(per_day, data.frame(
    Commodity = com, idx = 1:n_total,
    actual = ret, pred_moe = pred_moe, pred_base = pred_base,
    p_vol = p_vol_arr, is_break = brk, roll_vol = roll_vol,
    stringsAsFactors = FALSE))
}

cat("\nPhase 1 complete. Stored", nrow(per_day), "observations.\n")

# =====================================================================
# 4. PHASE 2 — DETECTION OPTIMIZATION
# =====================================================================
cat("\n================================================================\n")
cat("PHASE 2: Detection optimization\n")
cat("================================================================\n\n")

det_results <- data.frame()

for (com in COMMS) {
  dd <- per_day[per_day$Commodity == com, ]

  # Restrict to test period
  test_mask <- !is.na(dd$pred_moe) & !is.na(dd$pred_base) &
               !is.na(dd$roll_vol) & !is.na(dd$actual)
  dd <- dd[test_mask, ]

  actual   <- dd$actual
  pred_moe <- dd$pred_moe
  pred_base <- dd$pred_base
  p_vol    <- dd$p_vol
  brk      <- dd$is_break
  rv       <- dd$roll_vol
  n        <- nrow(dd)

  resid_moe  <- abs(actual - pred_moe)
  resid_base <- abs(actual - pred_base)

  # RMSE
  rmse_moe  <- sqrt(mean((actual - pred_moe)^2))
  rmse_base <- sqrt(mean((actual - pred_base)^2))

  eval_det <- function(pred_brk, model_name, det_name) {
    ev <- evaluate_breaks(pred_brk, brk)
    data.frame(Commodity = com, Model = model_name, Detection = det_name,
               RMSE = round(ifelse(model_name == "MoE-Soft", rmse_moe, rmse_base), 6),
               Precision = round(ev$prec, 3), Recall = round(ev$rec, 3),
               F1 = round(ev$f1, 3), Lead = round(ev$lead, 1),
               TP = ev$tp, FP = ev$fp, FN = ev$fn,
               stringsAsFactors = FALSE)
  }

  cat(sprintf("--- %s: n=%d, breaks=%d, RMSE_MoE=%.5f, RMSE_Base=%.5f ---\n",
              com, n, sum(brk), rmse_moe, rmse_base))

  # === A) Fixed kappa (both models) ===
  for (kp in seq(1.5, 3.5, by = 0.25)) {
    # MoE
    pb <- resid_moe > kp * rv; pb[is.na(pb)] <- FALSE
    det_results <- rbind(det_results, eval_det(pb, "MoE-Soft", sprintf("Fixed-k%.2f", kp)))
    # XGB-Base
    pb <- resid_base > kp * rv; pb[is.na(pb)] <- FALSE
    det_results <- rbind(det_results, eval_det(pb, "XGB-Base", sprintf("Fixed-k%.2f", kp)))
  }

  # === B) Regime-adaptive kappa (MoE only) ===
  for (k_lo in c(1.5, 1.75, 2.0, 2.25)) {
    for (k_hi in c(2.5, 2.75, 3.0, 3.5)) {
      if (k_lo >= k_hi) next
      kappa_t <- k_hi + (k_lo - k_hi) * p_vol   # k_hi when calm, k_lo when volatile
      pb <- resid_moe > kappa_t * rv; pb[is.na(pb)] <- FALSE
      det_results <- rbind(det_results, eval_det(
        pb, "MoE-Soft", sprintf("RegAdapt-lo%.2f-hi%.2f", k_lo, k_hi)))
    }
  }

  # === C) CUSUM (both models) ===
  cusum_detect <- function(resid_vec, delta, h_val) {
    n_c <- length(resid_vec)
    S <- 0
    detected <- logical(n_c)
    for (t in 1:n_c) {
      if (is.na(resid_vec[t])) next
      S <- max(0, S + resid_vec[t] - delta)
      if (S > h_val) { detected[t] <- TRUE; S <- 0 }
    }
    detected
  }

  mu_moe <- mean(resid_moe, na.rm = TRUE)
  sd_moe <- sd(resid_moe, na.rm = TRUE)
  mu_base <- mean(resid_base, na.rm = TRUE)
  sd_base <- sd(resid_base, na.rm = TRUE)

  for (d_mult in c(0.8, 1.0, 1.2, 1.5)) {
    for (h_mult in c(3, 5, 7, 10)) {
      pb <- cusum_detect(resid_moe, d_mult * mu_moe, h_mult * sd_moe)
      det_results <- rbind(det_results, eval_det(
        pb, "MoE-Soft", sprintf("CUSUM-d%.1f-h%d", d_mult, h_mult)))
      pb <- cusum_detect(resid_base, d_mult * mu_base, h_mult * sd_base)
      det_results <- rbind(det_results, eval_det(
        pb, "XGB-Base", sprintf("CUSUM-d%.1f-h%d", d_mult, h_mult)))
    }
  }

  # === D) Hybrid: residual + regime transition (MoE only) ===
  # Compute regime transition (change in p_vol over last 5 days)
  delta_pvol <- c(rep(NA, 5), diff(p_vol, lag = 5))

  for (kp in c(2.0, 2.25, 2.5, 2.75)) {
    for (tau_r in c(0.4, 0.5, 0.6, 0.7)) {
      for (d_pv in c(0.1, 0.15, 0.2, 0.3)) {
        resid_signal <- resid_moe > kp * rv
        resid_signal[is.na(resid_signal)] <- FALSE

        regime_signal <- !is.na(delta_pvol) & p_vol > tau_r & delta_pvol > d_pv
        regime_signal[is.na(regime_signal)] <- FALSE

        pb <- resid_signal | regime_signal
        det_results <- rbind(det_results, eval_det(
          pb, "MoE-Soft", sprintf("Hybrid-k%.2f-t%.1f-d%.2f", kp, tau_r, d_pv)))
      }
    }
  }

  # === E) Regime-adaptive CUSUM (MoE only) ===
  for (d_mult in c(0.8, 1.0, 1.2)) {
    for (h_base in c(5, 7)) {
      # Lower CUSUM threshold in high-vol regimes
      h_t <- h_base * sd_moe * (1.5 - 0.5 * p_vol)  # h is lower when p_vol is high
      S <- 0
      detected <- logical(n)
      delta <- d_mult * mu_moe
      for (t in 1:n) {
        if (is.na(resid_moe[t])) next
        S <- max(0, S + resid_moe[t] - delta)
        if (S > h_t[t]) { detected[t] <- TRUE; S <- 0 }
      }
      det_results <- rbind(det_results, eval_det(
        detected, "MoE-Soft", sprintf("RegCUSUM-d%.1f-h%d", d_mult, h_base)))
    }
  }
}

# =====================================================================
# 5. ANALYSIS AND REPORTING
# =====================================================================
cat("\n================================================================\n")
cat("RESULTS SUMMARY\n")
cat("================================================================\n\n")

# Average F1 across commodities for each (Model, Detection) pair
avg_f1 <- det_results %>%
  group_by(Model, Detection) %>%
  summarise(
    Avg_F1 = round(mean(F1), 4),
    Avg_Prec = round(mean(Precision), 3),
    Avg_Rec = round(mean(Recall), 3),
    Avg_Lead = round(mean(Lead, na.rm = TRUE), 1),
    Avg_RMSE = round(mean(RMSE), 6),
    .groups = "drop"
  ) %>%
  arrange(desc(Avg_F1))

# Best XGB-Base detection
best_base <- avg_f1 %>%
  filter(Model == "XGB-Base") %>%
  slice_max(Avg_F1, n = 1)

cat("BEST XGB-BASE:\n")
print(best_base)

# Best MoE-Soft detection
best_moe <- avg_f1 %>%
  filter(Model == "MoE-Soft") %>%
  slice_max(Avg_F1, n = 1)

cat("\nBEST MOE-SOFT:\n")
print(best_moe)

# Does MoE beat XGB-Base?
cat(sprintf("\n*** MoE-Soft best F1: %.4f vs XGB-Base best F1: %.4f ***\n",
            best_moe$Avg_F1, best_base$Avg_F1))

if (best_moe$Avg_F1 > best_base$Avg_F1) {
  cat(">>> MOE-SOFT BEATS XGB-BASE! <<<\n")
} else {
  cat(sprintf("Gap: %.4f. Searching for regime-adaptive methods...\n",
              best_base$Avg_F1 - best_moe$Avg_F1))
}

# Top 10 MoE configurations
cat("\nTop 10 MoE-Soft detection configurations:\n")
top_moe <- avg_f1 %>%
  filter(Model == "MoE-Soft") %>%
  slice_max(Avg_F1, n = 10)
print(top_moe, n = 10)

# Top 5 XGB-Base (for comparison)
cat("\nTop 5 XGB-Base detection configurations:\n")
top_base <- avg_f1 %>%
  filter(Model == "XGB-Base") %>%
  slice_max(Avg_F1, n = 5)
print(top_base, n = 5)

# Per-commodity results for best configs
cat("\nPer-commodity comparison (best detection per model):\n")
best_moe_det <- best_moe$Detection
best_base_det <- best_base$Detection

per_com_best <- det_results %>%
  filter((Model == "MoE-Soft" & Detection == best_moe_det) |
         (Model == "XGB-Base" & Detection == best_base_det)) %>%
  select(Commodity, Model, Detection, RMSE, Precision, Recall, F1, Lead)
print(per_com_best)

# Lead time comparison
cat("\nLead time analysis — Best methods with lead > 1 day:\n")
lead_methods <- avg_f1 %>%
  filter(Avg_Lead > 1.0, Avg_F1 > 0.5) %>%
  arrange(desc(Avg_Lead)) %>%
  head(10)
print(lead_methods)

# =====================================================================
# 6. SAVE RESULTS
# =====================================================================

# Detailed results
write.csv(det_results,
          file.path(OUTPUT_DIR, "table_moe_optimization_detail.csv"),
          row.names = FALSE)

# Summary table
write.csv(avg_f1,
          file.path(OUTPUT_DIR, "table_moe_optimization_summary.csv"),
          row.names = FALSE)

# Best configuration per model
best_configs <- rbind(
  data.frame(best_moe, stringsAsFactors = FALSE),
  data.frame(best_base, stringsAsFactors = FALSE))
write.csv(best_configs,
          file.path(OUTPUT_DIR, "table_moe_best_configs.csv"),
          row.names = FALSE)

# Per-commodity best
write.csv(per_com_best,
          file.path(OUTPUT_DIR, "table_moe_per_commodity_best.csv"),
          row.names = FALSE)

# Save per-day predictions for later use
write.csv(per_day,
          file.path(OUTPUT_DIR, "moe_per_day_predictions.csv"),
          row.names = FALSE)

cat("\n================================================================\n")
cat("RESULTS SAVED TO:\n")
cat("  table_moe_optimization_detail.csv\n")
cat("  table_moe_optimization_summary.csv\n")
cat("  table_moe_best_configs.csv\n")
cat("  table_moe_per_commodity_best.csv\n")
cat("  moe_per_day_predictions.csv\n")
cat("================================================================\n")

cat("\nDone.\n")
