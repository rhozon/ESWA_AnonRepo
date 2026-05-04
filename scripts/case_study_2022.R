########################################################################
# case_study_2022.R — Retrospective Case Study: 2022 Russia-Ukraine Crisis
#
# Demonstrates end-to-end EWS: Detection -> ECM Projection -> Policy Alert
# Self-contained: runs its own walk-forward for KC_HRW_Wheat
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

suppressPackageStartupMessages({
  library(ggplot2)
  library(gridExtra)
})

TRAIN_WIN   <- 504
REFIT_EVERY <- 126

cat("================================================================\n")
cat("CASE STUDY: 2022 RUSSIA-UKRAINE KC HRW WHEAT CRISIS\n")
cat("================================================================\n\n")

# =====================================================================
# 1. LOAD DATA
# =====================================================================
dat <- load_and_prepare_data()

# Load ECM monthly parameters
ecm_params <- read.csv(file.path(OUTPUT_DIR, "table_ecm_monthly_parameters.csv"),
                       stringsAsFactors = FALSE)
cat("Loaded ECM parameters:", nrow(ecm_params), "rows\n\n")

# =====================================================================
# 2. RUN WALK-FORWARD FOR KC_HRW_WHEAT (XGB-Base + HMM regime probs)
# =====================================================================
cat("--- Running walk-forward for KC_HRW_Wheat ---\n")

com <- "KC_HRW_Wheat"
returns <- dat[[paste0("ret_", com)]]
n_total <- nrow(dat)
roll_vol <- rollapply(returns, ROLLING_WINDOW, sd, fill = NA, align = "right")
refit_points <- seq(TRAIN_WIN, n_total - 1, by = REFIT_EVERY)

preds_base <- rep(NA_real_, n_total)
preds_full <- rep(NA_real_, n_total)
p_vol_vec  <- rep(NA_real_, n_total)

for (ri in seq_along(refit_points)) {
  fp <- refit_points[ri]
  train_start <- max(1, fp - TRAIN_WIN + 1)
  train_end   <- fp
  test_start  <- fp + 1
  test_end    <- min(fp + REFIT_EVERY, n_total)
  if (test_start > n_total) break

  cat(sprintf("  [%d/%d] train: %d-%d | test: %d-%d\n",
              ri, length(refit_points), train_start, train_end, test_start, test_end))
  flush.console()

  full_window <- train_start:test_end
  full_ret    <- returns[full_window]
  n_train     <- train_end - train_start + 1
  n_test      <- test_end - test_start + 1

  # Fit HMM for regime probabilities
  probs_hmm <- fit_hmm_probs(full_ret)
  p_hmm_train <- probs_hmm[1:n_train]
  p_hmm_test  <- probs_hmm[(n_train + 1):(n_train + n_test)]

  # Store regime probs
  for (j in 1:n_test) {
    t_abs <- test_start + j - 1
    p_vol_vec[t_abs] <- ifelse(is.na(p_hmm_test[j]), 0.5, p_hmm_test[j])
  }

  train_ret <- returns[train_start:train_end]
  rv_train  <- roll_vol[train_start:train_end]
  rv_test   <- roll_vol[test_start:test_end]

  # --- XGB-Base (lags only) ---
  lag_train <- build_lag_matrix(train_ret)
  X_base_tr <- lag_train
  y_train <- train_ret
  valid_b <- complete.cases(X_base_tr, y_train)
  if (sum(valid_b) < 50) next

  xgb_params <- default_xgb_params()
  dtrain_b <- xgb.DMatrix(data = X_base_tr[valid_b, , drop = FALSE], label = y_train[valid_b])
  xgb_base <- tryCatch(xgb.train(xgb_params, dtrain_b, nrounds = 200, verbose = 0),
                        error = function(e) NULL)

  # --- RA-XGB-Full (lags + regime features) ---
  probs_msar  <- fit_msar_probs(full_ret)
  vol_msgarch <- fit_msgarch_vol(full_ret)
  p_msar_train <- probs_msar[1:n_train]
  p_msar_test  <- probs_msar[(n_train + 1):(n_train + n_test)]
  v_msg_train  <- vol_msgarch[1:n_train]
  v_msg_test   <- vol_msgarch[(n_train + 1):(n_train + n_test)]

  X_full_tr <- cbind(lag_train, P_HMM = p_hmm_train, P_MSAR = p_msar_train,
                     Vol_MSG = v_msg_train, RVol = rv_train)
  valid_f <- complete.cases(X_full_tr, y_train)
  if (sum(valid_f) < 50) next

  dtrain_f <- xgb.DMatrix(data = X_full_tr[valid_f, , drop = FALSE], label = y_train[valid_f])
  xgb_full <- tryCatch(xgb.train(xgb_params, dtrain_f, nrounds = 200, verbose = 0),
                        error = function(e) NULL)

  for (j in 1:n_test) {
    t_abs <- test_start + j - 1
    test_lags <- numeric(N_LAGS)
    for (l in 1:N_LAGS) {
      if ((t_abs - l) >= 1) test_lags[l] <- returns[t_abs - l]
    }

    # XGB-Base prediction
    if (!is.null(xgb_base)) {
      preds_base[t_abs] <- tryCatch(
        predict(xgb_base, matrix(test_lags, nrow = 1)),
        error = function(e) mean(train_ret))
    }

    # RA-XGB-Full prediction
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

cat("  Walk-forward complete.\n\n")

# Build per-day predictions data.frame
wp <- data.frame(
  idx      = 1:n_total,
  Date     = as.Date(dat$Date),
  actual   = returns,
  pred_base = preds_base,
  pred_full = preds_full,
  p_vol    = p_vol_vec,
  roll_vol = roll_vol,
  is_break = dat[[paste0("break_", com)]],
  stringsAsFactors = FALSE
)

# =====================================================================
# 3. EXTRACT WHEAT 2022 CRISIS PERIOD
# =====================================================================
cat("--- Extracting Wheat 2022 crisis period ---\n")

wheat_data <- data.frame(
  Date     = as.Date(dat$Date),
  Price    = dat[["KC_HRW_Wheat"]],
  Return   = dat[["ret_KC_HRW_Wheat"]],
  LogPrice = log(dat[["KC_HRW_Wheat"]]),
  IsBreak  = dat[["break_KC_HRW_Wheat"]],
  stringsAsFactors = FALSE
)
wheat_data <- wheat_data[order(wheat_data$Date), ]

invasion_date <- as.Date("2022-02-24")
crisis_start  <- as.Date("2022-01-01")
crisis_end    <- as.Date("2022-07-31")
context_start <- as.Date("2021-10-01")

wheat_crisis <- wheat_data[wheat_data$Date >= context_start &
                           wheat_data$Date <= crisis_end, ]

cat(sprintf("  Crisis window: %s to %s (%d observations)\n",
            crisis_start, crisis_end, sum(wheat_data$Date >= crisis_start &
                                          wheat_data$Date <= crisis_end)))

peak_idx <- which.max(wheat_crisis$Price)
peak_date <- wheat_crisis$Date[peak_idx]
peak_price <- wheat_crisis$Price[peak_idx]
pre_inv_idx <- which.min(abs(wheat_crisis$Date - invasion_date))
pre_invasion_price <- wheat_crisis$Price[max(1, pre_inv_idx - 1)]

cat(sprintf("  Pre-invasion price (Feb 23): $%.2f\n", pre_invasion_price))
cat(sprintf("  Peak price: $%.2f on %s\n", peak_price, peak_date))
cat(sprintf("  Price increase: %.1f%%\n",
            (peak_price / pre_invasion_price - 1) * 100))

# =====================================================================
# 4. DETECT BREAKS USING DIFFERENT MECHANISMS
# =====================================================================
cat("\n--- Tier detection timeline ---\n")

wp_crisis <- wp[!is.na(wp$Date) &
                wp$Date >= context_start &
                wp$Date <= crisis_end &
                !is.na(wp$pred_base), ]

# Tier 1: Regime probability
tier1_alerts  <- wp_crisis[!is.na(wp_crisis$p_vol) & wp_crisis$p_vol > 0.7, ]
tier1_relaxed <- wp_crisis[!is.na(wp_crisis$p_vol) & wp_crisis$p_vol > 0.5, ]

# Tier 2: Residual-based detection
wp_crisis$resid_full <- abs(wp_crisis$actual - wp_crisis$pred_full)
wp_crisis$resid_base <- abs(wp_crisis$actual - wp_crisis$pred_base)
wp_crisis$threshold  <- 2.5 * wp_crisis$roll_vol
tier2_full <- wp_crisis[!is.na(wp_crisis$resid_full) & !is.na(wp_crisis$threshold) &
                        wp_crisis$resid_full > wp_crisis$threshold, ]
tier2_base <- wp_crisis[!is.na(wp_crisis$resid_base) & !is.na(wp_crisis$threshold) &
                        wp_crisis$resid_base > wp_crisis$threshold, ]

# Find first detections after Feb 2022
first_tier1 <- if (nrow(tier1_alerts[tier1_alerts$Date >= as.Date("2022-02-01"), ]) > 0)
  min(tier1_alerts$Date[tier1_alerts$Date >= as.Date("2022-02-01")]) else NA

first_tier1_relaxed <- if (nrow(tier1_relaxed[tier1_relaxed$Date >= as.Date("2022-02-01"), ]) > 0)
  min(tier1_relaxed$Date[tier1_relaxed$Date >= as.Date("2022-02-01")]) else NA

first_tier2_base <- if (nrow(tier2_base[tier2_base$Date >= as.Date("2022-02-01"), ]) > 0)
  min(tier2_base$Date[tier2_base$Date >= as.Date("2022-02-01")]) else NA

first_tier2_full <- if (nrow(tier2_full[tier2_full$Date >= as.Date("2022-02-01"), ]) > 0)
  min(tier2_full$Date[tier2_full$Date >= as.Date("2022-02-01")]) else NA

cat(sprintf("  Tier 1 (p_vol > 0.7) first alert: %s\n", first_tier1))
cat(sprintf("  Tier 1 (p_vol > 0.5) first alert: %s\n", first_tier1_relaxed))
cat(sprintf("  Tier 2 (XGB-Base residual) first alert: %s\n", first_tier2_base))
cat(sprintf("  Tier 2 (RA-XGB-Full residual) first alert: %s\n", first_tier2_full))
cat(sprintf("  Invasion date: %s\n", invasion_date))

if (!is.na(first_tier1)) {
  lead_days <- as.numeric(invasion_date - first_tier1)
  cat(sprintf("  Tier 1 lead: %d days %s invasion\n", abs(lead_days),
              ifelse(lead_days > 0, "before", "after")))
}

# =====================================================================
# 5. ECM PROJECTIONS
# =====================================================================
cat("\n--- ECM price transmission projections ---\n")

wheat_shock_pct <- (peak_price / pre_invasion_price - 1) * 100
wheat_ecm <- ecm_params[grepl("KC_HRW_Wheat|[Ww]heat", ecm_params$Commodity), ]

cat(sprintf("\n  CBOT wheat shock: +%.1f%%\n", wheat_shock_pct))
cat("  ECM projections for developing countries:\n\n")

if (nrow(wheat_ecm) > 0) {
  for (i in 1:nrow(wheat_ecm)) {
    country <- wheat_ecm$Country[i]
    beta <- wheat_ecm$Beta_LongRun[i]
    alpha <- wheat_ecm$Alpha_Speed[i]
    hl <- wheat_ecm$HalfLife_Months[i]

    projected_impact <- wheat_shock_pct * beta
    cat(sprintf("  %s: beta=%.3f -> projected +%.1f%% local price increase\n",
                country, beta, projected_impact))
    hl_rounded <- if (!is.na(hl) && is.numeric(hl)) round(hl) else NA
    if (!is.na(hl_rounded)) {
      cat(sprintf("           alpha=%.3f, half-life=%d months\n", alpha, hl_rounded))
      cat(sprintf("           50%% transmitted by %s, 90%% by %s\n",
                  format(invasion_date + round(hl * 30.44), "%b %Y"),
                  format(invasion_date + round(hl * 30.44 * 3.32), "%b %Y")))
    } else {
      cat(sprintf("           alpha=%.3f, half-life=NA\n", alpha))
    }
  }
}

# Additional commodities
cat("\n  Additional commodities (CBOT shocks Feb-May 2022):\n")
for (comm in c("Corn", "Soybeans")) {
  comm_prices <- dat[[comm]]
  comm_dates  <- as.Date(dat$Date)

  pre_idx <- which.min(abs(comm_dates - invasion_date))
  pre_price <- comm_prices[max(1, pre_idx - 1)]

  post_mask <- comm_dates >= invasion_date & comm_dates <= as.Date("2022-06-30")
  if (sum(post_mask) > 0) {
    peak_p <- max(comm_prices[post_mask], na.rm = TRUE)
    shock <- (peak_p / pre_price - 1) * 100
    cat(sprintf("\n  %s: +%.1f%% CBOT shock\n", comm, shock))

    comm_ecm <- ecm_params[ecm_params$Commodity == comm, ]
    if (nrow(comm_ecm) > 0) {
      for (j in 1:min(3, nrow(comm_ecm))) {
        projected <- shock * comm_ecm$Beta_LongRun[j]
        hl_j <- comm_ecm$HalfLife_Months[j]
        hl_j_rounded <- if (!is.na(hl_j) && is.numeric(hl_j)) round(hl_j) else NA
        hl_str <- if (!is.na(hl_j_rounded)) sprintf("%d", hl_j_rounded) else "NA"
        cat(sprintf("    -> %s: +%.1f%% (beta=%.3f, HL=%s mo.)\n",
                    comm_ecm$Country[j], projected,
                    comm_ecm$Beta_LongRun[j], hl_str))
      }
    }
  }
}

# =====================================================================
# 6. CREATE FIGURE
# =====================================================================
cat("\n--- Creating case study figure ---\n")

wheat_plot_data <- wheat_crisis[, c("Date", "Price")]
wp_with_pvol <- merge(wheat_plot_data,
                      wp_crisis[, c("Date", "p_vol", "is_break")],
                      by = "Date", all.x = TRUE)

p1 <- ggplot(wp_with_pvol, aes(x = Date, y = Price)) +
  geom_line(linewidth = 0.7, color = "darkblue") +
  geom_vline(xintercept = as.numeric(invasion_date),
             linetype = "dashed", color = "red", linewidth = 0.8) +
  annotate("text", x = invasion_date + 5, y = max(wheat_crisis$Price, na.rm = TRUE) * 0.95,
           label = "Russia invades\nUkraine (Feb 24)",
           hjust = 0, size = 3, color = "red") +
  {if (!is.na(first_tier1_relaxed))
    geom_vline(xintercept = as.numeric(first_tier1_relaxed),
               linetype = "dotted", color = "orange", linewidth = 0.8)} +
  {if (!is.na(first_tier1_relaxed))
    annotate("text", x = first_tier1_relaxed - 3,
             y = max(wheat_crisis$Price, na.rm = TRUE) * 0.85,
             label = paste0("Tier 1\nalert"),
             hjust = 1, size = 2.8, color = "orange")} +
  geom_point(data = wp_with_pvol[!is.na(wp_with_pvol$is_break) &
                                 wp_with_pvol$is_break == TRUE, ],
             aes(x = Date, y = Price), color = "red", size = 1.5, shape = 17) +
  labs(title = "A) CBOT KC HRW Wheat Price (Oct 2021 - Jul 2022)",
       y = "Price (USD/bushel)", x = "") +
  theme_minimal(base_size = 10) +
  theme(plot.title = element_text(face = "bold", size = 10))

pvol_data <- wp_with_pvol[!is.na(wp_with_pvol$p_vol), ]
if (nrow(pvol_data) > 0) {
  p2 <- ggplot(pvol_data, aes(x = Date, y = p_vol)) +
    geom_line(linewidth = 0.7, color = "purple") +
    geom_hline(yintercept = 0.5, linetype = "dashed", color = "gray50") +
    geom_hline(yintercept = 0.7, linetype = "dotted", color = "gray50") +
    geom_vline(xintercept = as.numeric(invasion_date),
               linetype = "dashed", color = "red", linewidth = 0.8) +
    annotate("text", x = as.Date("2021-11-01"), y = 0.55,
             label = "tau = 0.5", size = 2.5, color = "gray40") +
    annotate("text", x = as.Date("2021-11-01"), y = 0.75,
             label = "tau = 0.7", size = 2.5, color = "gray40") +
    labs(title = "B) Regime Probability P(high-volatility)",
         y = "P(high-vol)", x = "") +
    ylim(0, 1) +
    theme_minimal(base_size = 10) +
    theme(plot.title = element_text(face = "bold", size = 10))
} else {
  p2 <- ggplot() + annotate("text", x = 0.5, y = 0.5,
                             label = "No p_vol data in window") +
    theme_void()
}

# Panel C: ECM transmission timeline
ecm_timeline <- data.frame(Country = character(), Month = numeric(),
                           Pct_Transmitted = numeric(), stringsAsFactors = FALSE)

if (nrow(wheat_ecm) > 0) {
  for (i in 1:nrow(wheat_ecm)) {
    alpha_val <- wheat_ecm$Alpha_Speed[i]
    country_name <- wheat_ecm$Country[i]
    if (is.na(alpha_val)) next
    for (m in 0:60) {
      pct <- 1 - (1 + alpha_val)^m
      pct <- max(0, min(1, pct))
      ecm_timeline <- rbind(ecm_timeline, data.frame(
        Country = country_name, Month = m,
        Pct_Transmitted = pct * 100, stringsAsFactors = FALSE))
    }
  }

  if (nrow(ecm_timeline) > 0) {
    p3 <- ggplot(ecm_timeline, aes(x = Month, y = Pct_Transmitted, color = Country)) +
      geom_line(linewidth = 0.8) +
      geom_hline(yintercept = 50, linetype = "dashed", color = "gray50") +
      annotate("text", x = 55, y = 53, label = "50% transmitted",
               size = 2.5, color = "gray40") +
      labs(title = "C) ECM: KC HRW Wheat shock transmission to local markets",
           y = "% of CBOT shock transmitted", x = "Months after CBOT shock") +
      theme_minimal(base_size = 10) +
      theme(plot.title = element_text(face = "bold", size = 10),
            legend.position = "bottom", legend.title = element_blank())
  } else {
    p3 <- ggplot() + annotate("text", x = 0.5, y = 0.5,
                              label = "No wheat ECM pairs with valid alpha") + theme_void()
  }
} else {
  p3 <- ggplot() + annotate("text", x = 0.5, y = 0.5,
                            label = "No wheat ECM pairs") + theme_void()
}

fig <- arrangeGrob(p1, p2, p3, ncol = 1, heights = c(1, 0.7, 0.9))
ggsave(file.path(OUTPUT_DIR, "fig_case_study_2022.png"),
       fig, width = 10, height = 9, dpi = 300)
cat("  Saved: fig_case_study_2022.png\n")

# =====================================================================
# 7. SUMMARY TABLE
# =====================================================================
cat("\n--- Creating case study summary table ---\n")

summary_rows <- list()
summary_rows[[1]] <- data.frame(Event = "CBOT wheat pre-invasion price",
  Date = format(invasion_date - 1, "%Y-%m-%d"),
  Value = sprintf("$%.2f/bushel", pre_invasion_price), stringsAsFactors = FALSE)
summary_rows[[2]] <- data.frame(Event = "Russia invades Ukraine",
  Date = format(invasion_date, "%Y-%m-%d"),
  Value = "Geopolitical shock", stringsAsFactors = FALSE)
summary_rows[[3]] <- data.frame(Event = "CBOT wheat peak",
  Date = format(peak_date, "%Y-%m-%d"),
  Value = sprintf("$%.2f (+%.0f%%)", peak_price, wheat_shock_pct), stringsAsFactors = FALSE)

if (!is.na(first_tier1_relaxed)) {
  summary_rows[[length(summary_rows) + 1]] <- data.frame(
    Event = "Tier 1 alert (p_vol > 0.5)",
    Date = format(first_tier1_relaxed, "%Y-%m-%d"),
    Value = sprintf("%d days %s invasion",
                    abs(as.numeric(invasion_date - first_tier1_relaxed)),
                    ifelse(first_tier1_relaxed < invasion_date, "before", "after")),
    stringsAsFactors = FALSE)
}
if (!is.na(first_tier2_base)) {
  summary_rows[[length(summary_rows) + 1]] <- data.frame(
    Event = "Tier 2 alert (XGB-Base residual)",
    Date = format(first_tier2_base, "%Y-%m-%d"),
    Value = sprintf("%d days %s invasion",
                    abs(as.numeric(invasion_date - first_tier2_base)),
                    ifelse(first_tier2_base < invasion_date, "before", "after")),
    stringsAsFactors = FALSE)
}

if (nrow(wheat_ecm) > 0) {
  for (i in 1:nrow(wheat_ecm)) {
    proj_pct <- wheat_shock_pct * wheat_ecm$Beta_LongRun[i]
    hl_val <- wheat_ecm$HalfLife_Months[i]
    hl_str <- if (!is.na(hl_val) && is.numeric(hl_val)) sprintf("%d", round(hl_val)) else "NA"
    summary_rows[[length(summary_rows) + 1]] <- data.frame(
      Event = sprintf("ECM: %s wheat impact", wheat_ecm$Country[i]),
      Date = sprintf("HL = %s months", hl_str),
      Value = sprintf("+%.1f%% (beta=%.3f)", proj_pct, wheat_ecm$Beta_LongRun[i]),
      stringsAsFactors = FALSE)
  }
}

summary_df <- do.call(rbind, summary_rows)
write.csv(summary_df, file.path(OUTPUT_DIR, "table_case_study_2022.csv"), row.names = FALSE)
cat("  Saved: table_case_study_2022.csv\n")
print(summary_df)

cat("\n================================================================\n")
cat("CASE STUDY COMPLETE\n")
cat("================================================================\n")
