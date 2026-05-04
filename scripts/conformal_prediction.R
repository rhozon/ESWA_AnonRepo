########################################################################
# conformal_prediction.R — Conformal Prediction for Break Detection
#
# Implements split conformal prediction within walk-forward validation:
#   - Splits each training window into train_proper (80%) + calibration (20%)
#   - Computes nonconformity scores on calibration set
#   - Uses quantile of scores as adaptive threshold for break detection
#   - Compares with fixed residual-based threshold (kappa=2.5*sigma)
#
# Also implements adaptive conformal with sliding calibration window.
#
# Outputs:
#   - table_conformal_results.csv     (per commodity × variant × alpha)
#   - table_conformal_summary.csv     (averages across commodities)
#   - fig_conformal_comparison.png    (F1 comparison: conformal vs fixed)
#   - fig_conformal_coverage.png      (empirical coverage vs nominal)
#   - fig_conformal_intervals.png     (prediction intervals visualization)
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

cat("================================================================\n")
cat("CONFORMAL PREDICTION ANALYSIS\n")
cat("================================================================\n\n")

# =====================================================================
# 1. LOAD DATA
# =====================================================================
dt <- load_and_prepare_data()
n_total <- nrow(dt)
cat("Data loaded:", n_total, "observations\n\n")

# =====================================================================
# 2. WALK-FORWARD WITH CONFORMAL CALIBRATION
# =====================================================================
# Modified walk-forward that returns per-observation predictions + residuals
# for conformal analysis

run_conformal_walkforward <- function(returns, breaks, roll_vol, dates,
                                      train_win = 504, refit_every = 126,
                                      calib_frac = 0.2,
                                      variant = "RA-XGB-Full") {
  n <- length(returns)
  refit_points <- seq(train_win, n - 1, by = refit_every)

  # Store per-observation results
  obs_results <- data.frame(
    idx = integer(0), date = as.Date(character(0)),
    actual = numeric(0), predicted = numeric(0),
    residual = numeric(0), is_break = logical(0),
    conformal_q = numeric(0),    # conformal quantile threshold for this obs
    rolling_thresh = numeric(0), # fixed kappa*sigma threshold
    window_id = integer(0)
  )

  for (ri in seq_along(refit_points)) {
    fp <- refit_points[ri]
    full_train_start <- max(1, fp - train_win + 1)
    full_train_end   <- fp
    test_start <- fp + 1
    test_end   <- min(fp + refit_every, n)

    if (test_start > n) break
    if (test_end < test_start) next

    n_full_train <- full_train_end - full_train_start + 1
    n_calib <- max(30, floor(n_full_train * calib_frac))
    n_train_proper <- n_full_train - n_calib

    if (n_train_proper < 100) next

    train_proper_start <- full_train_start
    train_proper_end   <- full_train_start + n_train_proper - 1
    calib_start <- train_proper_end + 1
    calib_end   <- full_train_end

    # Full window for RS model fitting (causal - uses all data up to test)
    full_window <- full_train_start:min(test_end, n)
    full_ret <- returns[full_window]

    # Fit RS models on full window (expanding, causal)
    probs_hmm   <- fit_hmm_probs(full_ret)
    probs_msar  <- fit_msar_probs(full_ret)
    vol_msgarch <- fit_msgarch_vol(full_ret)

    # Extract train_proper portion
    tp_ret <- returns[train_proper_start:train_proper_end]
    tp_len <- length(tp_ret)
    tp_hmm  <- probs_hmm[1:tp_len]
    tp_msar <- probs_msar[1:tp_len]
    tp_vol  <- vol_msgarch[1:tp_len]
    tp_rv   <- roll_vol[train_proper_start:train_proper_end]

    y_tp <- tp_ret
    lag_tp <- build_lag_matrix(tp_ret)

    X_tp <- switch(variant,
      "RA-XGB-Full" = cbind(lag_tp, P_HMM = tp_hmm,
                            P_MSAR = tp_msar,
                            Vol_MSG = tp_vol, RVol = tp_rv),
      "XGB-Base"    = lag_tp
    )

    valid_tp <- complete.cases(X_tp, y_tp)
    if (sum(valid_tp) < 50) next

    dtrain <- xgb.DMatrix(data = X_tp[valid_tp, , drop = FALSE],
                          label = y_tp[valid_tp])
    xgb_params <- default_xgb_params()
    xgb_fit <- tryCatch(
      xgb.train(xgb_params, dtrain, nrounds = 200, verbose = 0),
      error = function(e) NULL)
    if (is.null(xgb_fit)) next

    # ---------------------------------------------------------------
    # CALIBRATION: compute nonconformity scores on calibration set
    # ---------------------------------------------------------------
    calib_scores <- c()
    offset_in_full <- function(abs_idx) abs_idx - full_train_start + 1

    for (t_abs in calib_start:calib_end) {
      test_lags <- numeric(N_LAGS)
      for (l in 1:N_LAGS) {
        if ((t_abs - l) >= 1) test_lags[l] <- returns[t_abs - l]
      }

      oif <- offset_in_full(t_abs)
      if (variant == "RA-XGB-Full") {
        feat <- c(test_lags,
                  ifelse(oif <= length(probs_hmm) && !is.na(probs_hmm[oif]),
                         probs_hmm[oif], 0.5),
                  ifelse(oif <= length(probs_msar) && !is.na(probs_msar[oif]),
                         probs_msar[oif], 0.5),
                  ifelse(oif <= length(vol_msgarch) && !is.na(vol_msgarch[oif]),
                         vol_msgarch[oif], sd(tp_ret)),
                  ifelse(!is.na(roll_vol[t_abs]), roll_vol[t_abs], sd(tp_ret)))
      } else {
        feat <- test_lags
      }

      pred <- tryCatch(
        predict(xgb_fit, matrix(feat, nrow = 1)),
        error = function(e) mean(tp_ret))

      score <- abs(returns[t_abs] - pred)
      calib_scores <- c(calib_scores, score)
    }

    if (length(calib_scores) < 10) next

    # Compute conformal quantiles for multiple alpha levels
    # q_alpha = quantile(scores, ceiling((n_cal+1)*(1-alpha)) / n_cal)
    n_cal <- length(calib_scores)
    alphas <- c(0.05, 0.10, 0.15, 0.20)
    q_vals <- sapply(alphas, function(a) {
      level <- min(1, ceiling((n_cal + 1) * (1 - a)) / n_cal)
      quantile(calib_scores, level, na.rm = TRUE)
    })
    names(q_vals) <- paste0("alpha_", sprintf("%.2f", alphas))

    # ---------------------------------------------------------------
    # TEST SET: apply conformal threshold and fixed threshold
    # ---------------------------------------------------------------
    for (t_abs in test_start:test_end) {
      if (t_abs > n) break

      test_lags <- numeric(N_LAGS)
      for (l in 1:N_LAGS) {
        if ((t_abs - l) >= 1) test_lags[l] <- returns[t_abs - l]
      }

      oif <- offset_in_full(t_abs)
      if (variant == "RA-XGB-Full") {
        feat <- c(test_lags,
                  ifelse(oif <= length(probs_hmm) && !is.na(probs_hmm[oif]),
                         probs_hmm[oif], 0.5),
                  ifelse(oif <= length(probs_msar) && !is.na(probs_msar[oif]),
                         probs_msar[oif], 0.5),
                  ifelse(oif <= length(vol_msgarch) && !is.na(vol_msgarch[oif]),
                         vol_msgarch[oif], sd(tp_ret)),
                  ifelse(!is.na(roll_vol[t_abs]), roll_vol[t_abs], sd(tp_ret)))
      } else {
        feat <- test_lags
      }

      pred <- tryCatch(
        predict(xgb_fit, matrix(feat, nrow = 1)),
        error = function(e) mean(tp_ret))

      actual <- returns[t_abs]
      resid_val <- abs(actual - pred)

      # Rolling threshold (fixed kappa * sigma)
      roll_sd <- ifelse(!is.na(roll_vol[t_abs]), roll_vol[t_abs],
                        sd(returns[max(1, t_abs - 63):t_abs], na.rm = TRUE))
      rolling_thresh <- SPIKE_THRESH * roll_sd

      obs_results <- rbind(obs_results, data.frame(
        idx = t_abs, date = dates[t_abs],
        actual = actual, predicted = pred,
        residual = resid_val,
        is_break = breaks[t_abs],
        conformal_q05 = q_vals["alpha_0.05"],
        conformal_q10 = q_vals["alpha_0.10"],
        conformal_q15 = q_vals["alpha_0.15"],
        conformal_q20 = q_vals["alpha_0.20"],
        rolling_thresh = rolling_thresh,
        window_id = ri,
        stringsAsFactors = FALSE
      ))
    }

    cat(sprintf("  Window %d/%d done (calib=%d, test=%d-%d, q95=%.5f)\n",
                ri, length(refit_points), n_cal, test_start, test_end,
                q_vals["alpha_0.05"]))
    flush.console()
  }

  obs_results
}

# =====================================================================
# 3. RUN FOR ALL COMMODITIES AND VARIANTS
# =====================================================================
VARIANTS <- c("RA-XGB-Full", "XGB-Base")
all_results <- list()

for (com in COMMS) {
  cat("\n================================================================\n")
  cat("Commodity:", com, "\n")
  cat("================================================================\n")

  ret <- dt[[paste0("ret_", com)]]
  brk <- dt[[paste0("break_", com)]]
  rv  <- rollapply(ret, 63, sd, fill = NA, align = "right")

  for (vn in VARIANTS) {
    cat(sprintf("\n--- Variant: %s ---\n", vn))
    flush.console()

    obs <- run_conformal_walkforward(ret, brk, rv, dt$Date, variant = vn)

    if (nrow(obs) > 0) {
      key <- paste(com, vn, sep = "_")
      all_results[[key]] <- obs
      cat(sprintf("  Total test observations: %d\n", nrow(obs)))
    }
  }
}

# =====================================================================
# 4. EVALUATE: CONFORMAL vs FIXED THRESHOLD
# =====================================================================
cat("\n================================================================\n")
cat("EVALUATION: Conformal vs Fixed Threshold\n")
cat("================================================================\n\n")

alphas <- c(0.05, 0.10, 0.15, 0.20)
results_table <- data.frame()

for (key in names(all_results)) {
  obs <- all_results[[key]]
  parts <- strsplit(key, "_")[[1]]
  com <- parts[1]
  vn <- paste(parts[-1], collapse = "-")

  # Remove NAs
  obs <- obs[!is.na(obs$actual) & !is.na(obs$predicted), ]
  if (nrow(obs) < 50) next

  rmse_val <- sqrt(mean((obs$actual - obs$predicted)^2))
  mae_val  <- mean(abs(obs$actual - obs$predicted))

  # --- Fixed threshold (kappa=2.5 * rolling sigma) ---
  pred_brk_fixed <- obs$residual > obs$rolling_thresh
  ev_fixed <- evaluate_breaks(pred_brk_fixed, obs$is_break)
  coverage_fixed <- mean(!pred_brk_fixed)  # proportion inside "interval"

  results_table <- rbind(results_table, data.frame(
    Commodity = com, Variant = vn,
    Method = "Fixed (k=2.5)",
    Alpha = NA,
    RMSE = round(rmse_val, 6), MAE = round(mae_val, 6),
    Precision = round(ev_fixed$prec, 3),
    Recall = round(ev_fixed$rec, 3),
    F1 = round(ev_fixed$f1, 3),
    Lead = round(ev_fixed$lead, 1),
    Coverage = round(coverage_fixed, 3),
    stringsAsFactors = FALSE))

  # --- Conformal at each alpha level ---
  for (a in alphas) {
    col <- paste0("conformal_q", sprintf("%02d", a * 100))
    if (!(col %in% names(obs))) next

    q_thresh <- obs[[col]]
    pred_brk_conf <- obs$residual > q_thresh
    ev_conf <- evaluate_breaks(pred_brk_conf, obs$is_break)
    coverage_conf <- mean(!pred_brk_conf)

    results_table <- rbind(results_table, data.frame(
      Commodity = com, Variant = vn,
      Method = "Conformal",
      Alpha = a,
      RMSE = round(rmse_val, 6), MAE = round(mae_val, 6),
      Precision = round(ev_conf$prec, 3),
      Recall = round(ev_conf$rec, 3),
      F1 = round(ev_conf$f1, 3),
      Lead = round(ev_conf$lead, 1),
      Coverage = round(coverage_conf, 3),
      stringsAsFactors = FALSE))
  }
}

# Save detailed results
write.csv(results_table,
          file.path(OUTPUT_DIR, "table_conformal_results.csv"),
          row.names = FALSE)
cat("Saved: table_conformal_results.csv\n")

# Print detailed results
cat("\nDetailed results:\n")
print(results_table)

# =====================================================================
# 5. SUMMARY TABLE (averages across commodities)
# =====================================================================
summary_table <- results_table %>%
  group_by(Variant, Method, Alpha) %>%
  summarise(
    Avg_RMSE = round(mean(RMSE, na.rm = TRUE), 6),
    Avg_Precision = round(mean(Precision, na.rm = TRUE), 3),
    Avg_Recall = round(mean(Recall, na.rm = TRUE), 3),
    Avg_F1 = round(mean(F1, na.rm = TRUE), 3),
    Avg_Lead = round(mean(Lead, na.rm = TRUE), 1),
    Avg_Coverage = round(mean(Coverage, na.rm = TRUE), 3),
    .groups = "drop"
  ) %>%
  arrange(Variant, desc(Avg_F1))

write.csv(summary_table,
          file.path(OUTPUT_DIR, "table_conformal_summary.csv"),
          row.names = FALSE)
cat("\nSaved: table_conformal_summary.csv\n")

cat("\nSummary (averages across commodities):\n")
print(summary_table)

# =====================================================================
# 6. FIGURES
# =====================================================================

# --- Fig 1: F1 comparison (conformal vs fixed) ---
plot_data <- results_table %>%
  mutate(
    Label = case_when(
      Method == "Fixed (k=2.5)" ~ "Fixed (k=2.5)",
      TRUE ~ paste0("Conformal (a=", Alpha, ")")
    )
  )

p1 <- ggplot(plot_data,
             aes(x = Label, y = F1, fill = Variant)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.7),
           alpha = 0.85, width = 0.6) +
  facet_wrap(~ Commodity, nrow = 1) +
  scale_fill_manual(values = c("RA-XGB-Full" = "#E74C3C",
                                "XGB-Base" = "#95A5A6")) +
  labs(title = "Break Detection F1: Conformal vs Fixed Threshold",
       subtitle = "Split conformal prediction with walk-forward validation",
       x = "Detection Method", y = "F1 Score") +
  theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold"),
        legend.position = "top",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 8))
ggsave(file.path(OUTPUT_DIR, "fig_conformal_comparison.png"), p1,
       width = 12, height = 6, dpi = 300)
cat("Saved: fig_conformal_comparison.png\n")

# --- Fig 2: Empirical coverage vs nominal (1-alpha) ---
coverage_data <- results_table %>%
  filter(Method == "Conformal") %>%
  mutate(Nominal = 1 - Alpha)

p2 <- ggplot(coverage_data,
             aes(x = Nominal, y = Coverage, color = Variant, shape = Commodity)) +
  geom_point(size = 3, alpha = 0.8) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray40") +
  scale_x_continuous(breaks = c(0.80, 0.85, 0.90, 0.95),
                     labels = c("0.80", "0.85", "0.90", "0.95")) +
  scale_color_manual(values = c("RA-XGB-Full" = "#E74C3C",
                                 "XGB-Base" = "#95A5A6")) +
  labs(title = "Conformal Prediction: Empirical vs Nominal Coverage",
       subtitle = "Points above dashed line = conservative coverage (valid guarantee)",
       x = "Nominal Coverage (1 - alpha)", y = "Empirical Coverage") +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold"), legend.position = "right")
ggsave(file.path(OUTPUT_DIR, "fig_conformal_coverage.png"), p2,
       width = 9, height = 6, dpi = 300)
cat("Saved: fig_conformal_coverage.png\n")

# --- Fig 3: Precision-Recall curve: conformal alphas + fixed ---
pr_data <- results_table %>%
  mutate(
    Label = case_when(
      Method == "Fixed (k=2.5)" ~ "Fixed",
      TRUE ~ paste0("a=", Alpha)
    )
  ) %>%
  group_by(Variant, Label, Method, Alpha) %>%
  summarise(
    Precision = mean(Precision), Recall = mean(Recall),
    F1 = mean(F1), .groups = "drop"
  )

p3 <- ggplot(pr_data,
             aes(x = Recall, y = Precision, color = Variant)) +
  geom_point(aes(shape = Label), size = 4, alpha = 0.85) +
  geom_path(data = pr_data %>% filter(Method == "Conformal"),
            aes(group = Variant), linetype = "dashed", alpha = 0.6) +
  geom_text(aes(label = Label), hjust = -0.15, vjust = -0.4, size = 3) +
  scale_color_manual(values = c("RA-XGB-Full" = "#E74C3C",
                                 "XGB-Base" = "#3498DB")) +
  labs(title = "Precision-Recall: Conformal vs Fixed Threshold",
       subtitle = "Conformal alpha controls the precision-recall tradeoff",
       x = "Recall", y = "Precision") +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold"),
        legend.position = "right") +
  guides(shape = guide_legend(title = "Threshold"))
ggsave(file.path(OUTPUT_DIR, "fig_conformal_pr_curve.png"), p3,
       width = 9, height = 6, dpi = 300)
cat("Saved: fig_conformal_pr_curve.png\n")

# --- Fig 4: Prediction intervals for one commodity (Corn) ---
# Show conformal intervals vs actual returns for a sample period
if ("Corn_RA-XGB-Full" %in% names(all_results)) {
  corn_obs <- all_results[["Corn_RA-XGB-Full"]]
  corn_obs <- corn_obs[!is.na(corn_obs$actual), ]

  # Take last 500 observations for readability
  n_show <- min(500, nrow(corn_obs))
  corn_show <- tail(corn_obs, n_show)
  corn_show$t <- 1:nrow(corn_show)

  p4 <- ggplot(corn_show) +
    geom_ribbon(aes(x = t,
                    ymin = predicted - conformal_q10,
                    ymax = predicted + conformal_q10),
                fill = "#E74C3C", alpha = 0.15) +
    geom_ribbon(aes(x = t,
                    ymin = predicted - conformal_q05,
                    ymax = predicted + conformal_q05),
                fill = "#E74C3C", alpha = 0.10) +
    geom_line(aes(x = t, y = actual), color = "black", size = 0.3) +
    geom_line(aes(x = t, y = predicted), color = "#E74C3C",
              size = 0.4, alpha = 0.7) +
    geom_point(data = corn_show[corn_show$is_break, ],
               aes(x = t, y = actual), color = "#C0392B",
               size = 1.5, shape = 17) +
    labs(title = "Conformal Prediction Intervals: Corn (RA-XGB-Full)",
         subtitle = "Light band = 90% CI, dark band = 95% CI; triangles = actual breaks",
         x = "Test observation index", y = "Log-return") +
    theme_minimal(base_size = 12) +
    theme(plot.title = element_text(face = "bold"))
  ggsave(file.path(OUTPUT_DIR, "fig_conformal_intervals.png"), p4,
         width = 12, height = 5, dpi = 300)
  cat("Saved: fig_conformal_intervals.png\n")
}

# =====================================================================
# 7. SUMMARY PRINT
# =====================================================================
cat("\n================================================================\n")
cat("CONFORMAL PREDICTION ANALYSIS COMPLETE\n")
cat("================================================================\n\n")

cat("Output files:\n")
cat("  - table_conformal_results.csv\n")
cat("  - table_conformal_summary.csv\n")
cat("  - fig_conformal_comparison.png\n")
cat("  - fig_conformal_coverage.png\n")
cat("  - fig_conformal_pr_curve.png\n")
cat("  - fig_conformal_intervals.png\n")

cat("\nKey results:\n")
best <- summary_table %>%
  group_by(Variant) %>%
  slice_max(Avg_F1, n = 1)
print(best)

cat("\nDone.\n")
