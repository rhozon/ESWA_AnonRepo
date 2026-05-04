########################################################################
# conformal_aci.R — Adaptive Conformal Inference (ACI)
#
# Implements the ACI algorithm of Gibbs & Candès (2021):
#   α_{t+1} = α_t + γ(α - err_t)
# where err_t = 1{y_t not in C_t(x_t)}
#
# This replaces the ad-hoc heuristic α_adj = 0.7*α with a
# theoretically grounded approach that provides long-run
# coverage guarantees under distribution shift.
#
# EFFICIENT: Runs walk-forward ONCE per (commodity, variant), storing
# predictions + calibration scores. Then sweeps (alpha, gamma) offline.
#
# Outputs:
#   - table_conformal_aci_results.csv   (per commodity × variant × alpha × gamma)
#   - table_conformal_aci_summary.csv   (averages across commodities)
#   - table_conformal_aci_comparison.csv (ACI vs static conformal)
#   - fig_conformal_aci_coverage.png    (empirical coverage ACI vs static)
#   - fig_conformal_aci_alpha_path.png  (alpha_t trajectory over time)
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

cat("================================================================\n")
cat("ADAPTIVE CONFORMAL INFERENCE (ACI) — Gibbs & Candès (2021)\n")
cat("================================================================\n\n")

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
GAMMA_VALUES <- c(0.005, 0.01, 0.02, 0.05)
ALPHAS <- c(0.05, 0.10, 0.15, 0.20)

# =====================================================================
# 2. LOAD DATA
# =====================================================================
dt <- load_and_prepare_data()
n_total <- nrow(dt)
cat("Data loaded:", n_total, "observations\n\n")

# =====================================================================
# 3. WALK-FORWARD: collect predictions + calibration scores per window
# =====================================================================
collect_walkforward_data <- function(returns, breaks, roll_vol, dates,
                                      train_win = 504, refit_every = 126,
                                      calib_frac = 0.2,
                                      variant = "RA-XGB-Full") {
  n <- length(returns)
  refit_points <- seq(train_win, n - 1, by = refit_every)

  # Per-observation: idx, actual, predicted, residual, is_break, window_id
  obs_list <- list()
  # Per-window: calibration scores
  calib_list <- list()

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

    full_window <- full_train_start:min(test_end, n)
    full_ret <- returns[full_window]

    probs_hmm   <- fit_hmm_probs(full_ret)
    probs_msar  <- fit_msar_probs(full_ret)
    vol_msgarch <- fit_msgarch_vol(full_ret)

    tp_ret <- returns[train_proper_start:train_proper_end]
    tp_len <- length(tp_ret)
    tp_hmm  <- probs_hmm[1:tp_len]
    tp_msar <- probs_msar[1:tp_len]
    tp_vol  <- vol_msgarch[1:tp_len]
    tp_rv   <- roll_vol[train_proper_start:train_proper_end]

    y_tp <- tp_ret
    lag_tp <- build_lag_matrix(tp_ret)

    X_tp <- switch(variant,
      "RA-XGB-Full" = cbind(lag_tp, P_HMM = tp_hmm, P_MSAR = tp_msar,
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

    offset_in_full <- function(abs_idx) abs_idx - full_train_start + 1

    # --- Calibration scores ---
    calib_scores <- c()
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
      pred <- tryCatch(predict(xgb_fit, matrix(feat, nrow = 1)),
                        error = function(e) mean(tp_ret))
      calib_scores <- c(calib_scores, abs(returns[t_abs] - pred))
    }
    if (length(calib_scores) < 10) next
    calib_list[[ri]] <- calib_scores

    # --- Test predictions ---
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
      pred <- tryCatch(predict(xgb_fit, matrix(feat, nrow = 1)),
                        error = function(e) mean(tp_ret))
      actual <- returns[t_abs]
      roll_sd <- ifelse(!is.na(roll_vol[t_abs]), roll_vol[t_abs],
                        sd(returns[max(1, t_abs - 63):t_abs], na.rm = TRUE))

      obs_list[[length(obs_list) + 1]] <- data.frame(
        idx = t_abs, date = dates[t_abs],
        actual = actual, predicted = pred,
        residual = abs(actual - pred),
        is_break = breaks[t_abs],
        rolling_thresh = SPIKE_THRESH * roll_sd,
        window_id = ri,
        stringsAsFactors = FALSE
      )
    }

    cat(sprintf("  Window %d/%d done (calib=%d, test=%d-%d)\n",
                ri, length(refit_points), length(calib_scores),
                test_start, test_end))
    flush.console()
  }

  obs_df <- do.call(rbind, obs_list)
  list(obs = obs_df, calib = calib_list)
}


# =====================================================================
# 4. APPLY ACI OFFLINE on stored predictions + calibration scores
# =====================================================================
apply_aci <- function(obs_df, calib_list, alpha_target, gamma) {
  n_obs <- nrow(obs_df)
  alpha_t <- alpha_target

  aci_thresh <- numeric(n_obs)
  static_thresh <- numeric(n_obs)
  alpha_path <- numeric(n_obs)

  current_calib <- NULL

  for (i in 1:n_obs) {
    wid <- obs_df$window_id[i]

    # Update calibration scores when window changes
    if (!is.null(calib_list[[wid]])) {
      current_calib <- calib_list[[wid]]
    }
    if (is.null(current_calib)) {
      aci_thresh[i] <- NA
      static_thresh[i] <- NA
      alpha_path[i] <- alpha_t
      next
    }

    n_cal <- length(current_calib)

    # Static conformal threshold
    static_level <- min(1, ceiling((n_cal + 1) * (1 - alpha_target)) / n_cal)
    static_thresh[i] <- quantile(current_calib, static_level, na.rm = TRUE)

    # ACI: threshold using clipped alpha_t
    alpha_clipped <- max(alpha_target / 2, min(2 * alpha_target, alpha_t))
    aci_level <- min(1, ceiling((n_cal + 1) * (1 - alpha_clipped)) / n_cal)
    aci_thresh[i] <- quantile(current_calib, aci_level, na.rm = TRUE)

    alpha_path[i] <- alpha_clipped

    # ACI update: α_{t+1} = α_t + γ(α - err_t)
    err_t <- as.numeric(obs_df$residual[i] > aci_thresh[i])
    alpha_t <- alpha_t + gamma * (alpha_target - err_t)
  }

  data.frame(
    obs_df,
    aci_threshold = aci_thresh,
    static_threshold = static_thresh,
    alpha_t = alpha_path
  )
}


# =====================================================================
# 5. RUN: Walk-forward once, then sweep (alpha, gamma)
# =====================================================================
VARIANTS <- c("RA-XGB-Full", "XGB-Base")
wf_cache <- list()  # cache walk-forward results per (commodity, variant)
eval_table <- data.frame()
all_aci_results <- list()

for (com in COMMS) {
  cat("\n================================================================\n")
  cat("Commodity:", com, "\n")
  cat("================================================================\n")

  ret <- dt[[paste0("ret_", com)]]
  brk <- dt[[paste0("break_", com)]]
  rv  <- rollapply(ret, 63, sd, fill = NA, align = "right")

  for (vn in VARIANTS) {
    cat(sprintf("\n--- Walk-forward: %s ---\n", vn))
    flush.console()

    # Run walk-forward ONCE
    wf_key <- paste(com, vn, sep = "|")
    wf_data <- collect_walkforward_data(ret, brk, rv, dt$Date, variant = vn)
    wf_cache[[wf_key]] <- wf_data

    if (nrow(wf_data$obs) < 50) {
      cat("  Insufficient observations, skipping\n")
      next
    }

    cat(sprintf("  Total test observations: %d\n", nrow(wf_data$obs)))
    rmse_val <- sqrt(mean((wf_data$obs$actual - wf_data$obs$predicted)^2,
                          na.rm = TRUE))

    # Now sweep (alpha, gamma) OFFLINE
    for (alpha in ALPHAS) {
      # Static conformal (gamma=NA, just one)
      aci_res <- apply_aci(wf_data$obs, wf_data$calib, alpha, gamma = 0)
      pred_brk_static <- aci_res$residual > aci_res$static_threshold
      pred_brk_static[is.na(pred_brk_static)] <- FALSE
      ev_s <- evaluate_breaks(pred_brk_static, aci_res$is_break)
      cov_s <- mean(!pred_brk_static, na.rm = TRUE)

      eval_table <- rbind(eval_table, data.frame(
        Commodity = com, Variant = vn,
        Method = "Static", Alpha = alpha, Gamma = NA,
        RMSE = round(rmse_val, 6),
        Precision = round(ev_s$prec, 3),
        Recall = round(ev_s$rec, 3),
        F1 = round(ev_s$f1, 3),
        Lead = round(ifelse(is.null(ev_s$lead), NA, ev_s$lead), 1),
        Coverage = round(cov_s, 3),
        Avg_Alpha_t = round(alpha, 4),
        stringsAsFactors = FALSE
      ))

      # ACI for each gamma
      for (gamma in GAMMA_VALUES) {
        aci_res <- apply_aci(wf_data$obs, wf_data$calib, alpha, gamma)

        pred_brk_aci <- aci_res$residual > aci_res$aci_threshold
        pred_brk_aci[is.na(pred_brk_aci)] <- FALSE
        ev_a <- evaluate_breaks(pred_brk_aci, aci_res$is_break)
        cov_a <- mean(!pred_brk_aci, na.rm = TRUE)

        eval_table <- rbind(eval_table, data.frame(
          Commodity = com, Variant = vn,
          Method = "ACI", Alpha = alpha, Gamma = gamma,
          RMSE = round(rmse_val, 6),
          Precision = round(ev_a$prec, 3),
          Recall = round(ev_a$rec, 3),
          F1 = round(ev_a$f1, 3),
          Lead = round(ifelse(is.null(ev_a$lead), NA, ev_a$lead), 1),
          Coverage = round(cov_a, 3),
          Avg_Alpha_t = round(mean(aci_res$alpha_t, na.rm = TRUE), 4),
          stringsAsFactors = FALSE
        ))

        # Store representative case for plotting
        aci_key <- paste(com, vn, alpha, gamma, sep = "|")
        all_aci_results[[aci_key]] <- aci_res

        cat(sprintf("    alpha=%.2f gamma=%.3f: P=%.3f R=%.3f F1=%.3f Cov=%.3f\n",
                    alpha, gamma, ev_a$prec, ev_a$rec, ev_a$f1, cov_a))
      }
    }
  }
}

# Save detailed results
write.csv(eval_table,
          file.path(OUTPUT_DIR, "table_conformal_aci_results.csv"),
          row.names = FALSE)
cat("\nSaved: table_conformal_aci_results.csv\n")


# =====================================================================
# 6. SUMMARY: averages across commodities
# =====================================================================
cat("\n================================================================\n")
cat("SUMMARY\n")
cat("================================================================\n\n")

summary_table <- eval_table %>%
  group_by(Variant, Method, Alpha, Gamma) %>%
  summarise(
    Avg_RMSE = round(mean(RMSE, na.rm = TRUE), 6),
    Avg_Precision = round(mean(Precision, na.rm = TRUE), 3),
    Avg_Recall = round(mean(Recall, na.rm = TRUE), 3),
    Avg_F1 = round(mean(F1, na.rm = TRUE), 3),
    Avg_Lead = round(mean(Lead, na.rm = TRUE), 1),
    Avg_Coverage = round(mean(Coverage, na.rm = TRUE), 3),
    Avg_Alpha_t = round(mean(Avg_Alpha_t, na.rm = TRUE), 4),
    .groups = "drop"
  ) %>%
  arrange(Variant, Alpha, desc(Avg_F1))

write.csv(summary_table,
          file.path(OUTPUT_DIR, "table_conformal_aci_summary.csv"),
          row.names = FALSE)
cat("Saved: table_conformal_aci_summary.csv\n")

cat("\nFull summary (averaged across commodities):\n")
print(as.data.frame(summary_table))

# Best ACI gamma per (Variant, Alpha)
aci_only <- summary_table %>% filter(Method == "ACI")
best_gamma <- aci_only %>%
  group_by(Variant, Alpha) %>%
  slice_max(Avg_F1, n = 1) %>%
  ungroup()

cat("\nBest gamma per (Variant, Alpha):\n")
print(as.data.frame(best_gamma))


# =====================================================================
# 7. COMPARISON TABLE
# =====================================================================
static_summary <- summary_table %>%
  filter(Method == "Static") %>%
  select(Variant, Alpha, Method, Avg_F1, Avg_Coverage)

best_aci_comp <- best_gamma %>%
  mutate(Method = paste0("ACI(g=", Gamma, ")")) %>%
  select(Variant, Alpha, Method, Avg_F1, Avg_Coverage)

comparison <- rbind(static_summary, best_aci_comp) %>%
  arrange(Variant, Alpha, Method)

write.csv(comparison,
          file.path(OUTPUT_DIR, "table_conformal_aci_comparison.csv"),
          row.names = FALSE)
cat("\nSaved: table_conformal_aci_comparison.csv\n")
cat("\nComparison:\n")
print(as.data.frame(comparison))


# =====================================================================
# 8. FIGURES
# =====================================================================

# --- Fig 1: Coverage comparison ---
fig_data <- summary_table %>%
  filter(Method == "ACI" & Gamma %in% c(0.005, 0.01, 0.05)) %>%
  mutate(Label = paste0("ACI(g=", Gamma, ")")) %>%
  select(Variant, Alpha, Label, Avg_Coverage) %>%
  bind_rows(
    static_summary %>% rename(Label = Method)
  ) %>%
  mutate(Nominal = 1 - Alpha)

p1 <- ggplot(fig_data,
             aes(x = Nominal, y = Avg_Coverage, color = Label, shape = Variant)) +
  geom_point(size = 3, alpha = 0.8) +
  geom_line(aes(group = interaction(Label, Variant)), alpha = 0.4) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray40") +
  scale_x_continuous(breaks = c(0.80, 0.85, 0.90, 0.95),
                     labels = c("0.80", "0.85", "0.90", "0.95")) +
  scale_color_manual(values = c("Static" = "#95A5A6",
                                 "ACI(g=0.005)" = "#3498DB",
                                 "ACI(g=0.01)" = "#E74C3C",
                                 "ACI(g=0.05)" = "#2ECC71")) +
  labs(title = "ACI vs Static Conformal: Empirical Coverage",
       subtitle = "ACI adapts alpha_t online (Gibbs & Candes, 2021)",
       x = "Nominal Coverage (1 - alpha)", y = "Empirical Coverage") +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold"), legend.position = "right")
ggsave(file.path(OUTPUT_DIR, "fig_conformal_aci_coverage.png"), p1,
       width = 10, height = 6, dpi = 300)
cat("Saved: fig_conformal_aci_coverage.png\n")

# --- Fig 2: Alpha_t trajectory ---
key_repr <- paste("Corn", "RA-XGB-Full", "0.05", "0.01", sep = "|")
if (key_repr %in% names(all_aci_results)) {
  repr_obs <- all_aci_results[[key_repr]]
  repr_obs$t <- 1:nrow(repr_obs)

  p2 <- ggplot(repr_obs, aes(x = t)) +
    geom_line(aes(y = alpha_t), color = "#E74C3C", linewidth = 0.5) +
    geom_hline(yintercept = 0.05, linetype = "dashed", color = "gray40") +
    geom_hline(yintercept = 0.025, linetype = "dotted", color = "gray60") +
    geom_hline(yintercept = 0.10, linetype = "dotted", color = "gray60") +
    annotate("text", x = 5, y = 0.052, label = "target alpha = 0.05",
             hjust = 0, size = 3, color = "gray40") +
    annotate("text", x = 5, y = 0.027, label = "alpha/2 = 0.025",
             hjust = 0, size = 3, color = "gray60") +
    annotate("text", x = 5, y = 0.102, label = "2*alpha = 0.10",
             hjust = 0, size = 3, color = "gray60") +
    labs(title = "ACI: Adaptive alpha_t Trajectory (Corn, RA-XGB-Full)",
         subtitle = "gamma=0.01, target alpha=0.05",
         x = "Test observation index", y = expression(alpha[t])) +
    theme_minimal(base_size = 12) +
    theme(plot.title = element_text(face = "bold"))
  ggsave(file.path(OUTPUT_DIR, "fig_conformal_aci_alpha_path.png"), p2,
         width = 10, height = 5, dpi = 300)
  cat("Saved: fig_conformal_aci_alpha_path.png\n")
}

cat("\n================================================================\n")
cat("ACI ANALYSIS COMPLETE\n")
cat("================================================================\n\n")
cat("Done.\n")
