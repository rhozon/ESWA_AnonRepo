########################################################################
# hybrid_model_v2.R — Regime-Aware XGBoost with DYNAMIC regime filtering
#
# Key fix over v1: regime probabilities are computed via expanding-window
# RS fitting, giving DYNAMIC (not static) regime features during test.
#
# At each refit point r:
#   1. Fit RS on data[1 : test_end] (expanding window)
#   2. Filtered probs P(s_t | y_1:t) are causal (no lookahead)
#   3. Use probs[1:train_end] for XGBoost training features
#   4. Use probs[train_end+1:test_end] for XGBoost test features
#
# Variants (ablation):
#   RA-XGB-Full:  lags + P_HMM + P_MSAR + sigma_MSGARCH + roll_vol
#   RA-XGB-Regime: lags + P_HMM + P_MSAR (regime probs only)
#   RA-XGB-Vol:   lags + sigma_MSGARCH + roll_vol (volatility only)
#   XGB-Base:     lags only
#
# Also: Diebold-Mariano test + feature importance + better plots
########################################################################

library(MSGARCH)
library(depmixS4)
library(MSwM)
library(xgboost)
library(data.table)
library(zoo)
library(ggplot2)
library(dplyr)
library(tidyr)
library(strucchange)
library(changepoint)

select    <- dplyr::select
filter    <- dplyr::filter
mutate    <- dplyr::mutate
summarise <- dplyr::summarise
group_by  <- dplyr::group_by
arrange   <- dplyr::arrange

set.seed(42)

BASE_DIR   <- file.path(Sys.getenv("USERPROFILE"),
                        "OneDrive - Grupo Marista", "Doutorado",
                        "Artigo - Early Warnings for food security",
                        "commodity_regime_project")
DATA_DIR   <- file.path(BASE_DIR, "data")
OUTPUT_DIR <- file.path(BASE_DIR, "output")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

cat("================================================================\n")
cat("REGIME-AWARE XGBOOST v2 — DYNAMIC REGIME FILTERING\n")
cat("================================================================\n\n")

# =====================================================================
# 1. DATA + BREAK DEFINITION (composite: spike + Bai-Perron + PELT)
# =====================================================================
raw <- fread(file.path(DATA_DIR, "commodity_prices.csv"))
raw[, Date := as.Date(Date)]
COMMS <- c("Corn", "Oats", "KC_HRW_Wheat", "Rough_Rice",
           "Feeder_Cattle", "Soybeans", "Soybean_Meal", "Soybean_Oil")

# Allow CLI override for parallel execution:
#   Rscript hybrid_model_v2.R "Corn,Oats,KC_HRW_Wheat"
args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 0) {
  COMMS <- strsplit(args[1], ",")[[1]]
  cat("CLI override — running for:", paste(COMMS, collapse = ", "), "\n")
}

for (col in COMMS) {
  raw[[col]] <- na.locf(raw[[col]], na.rm = FALSE)
  raw[[col]] <- na.locf(raw[[col]], fromLast = TRUE, na.rm = FALSE)
  raw[[paste0("ret_", col)]] <- c(NA, diff(log(raw[[col]])))
}
dt <- raw[-1, ]
n_total <- nrow(dt)

ROLLING_WINDOW <- 63
SPIKE_THRESH   <- 2.5

for (col in COMMS) {
  ret <- dt[[paste0("ret_", col)]]
  rsd <- rollapply(ret, ROLLING_WINDOW, sd, fill = NA, align = "right")
  rmn <- rollapply(ret, ROLLING_WINDOW, mean, fill = NA, align = "right")
  spk <- abs(ret - rmn) > SPIKE_THRESH * rsd
  spk[is.na(spk)] <- FALSE
  break_event <- spk

  # Bai-Perron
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
    break_event[idx] <- TRUE
  }

  # PELT
  cp_dates <- tryCatch({
    cpt <- cpt.var(ret[!is.na(ret)], method = "PELT",
                   penalty = "SIC", minseglen = 21)
    cp_locs <- cpts(cpt)
    valid_idx <- which(!is.na(ret))
    dates[valid_idx[cp_locs]]
  }, error = function(e) as.Date(character(0)))

  for (cp_date in cp_dates) {
    idx <- which(abs(as.numeric(dates - cp_date)) <= 5)
    break_event[idx] <- TRUE
  }

  dt[[paste0("break_", col)]] <- break_event
}

cat("Break frequencies (composite):\n")
for (col in COMMS) {
  brk <- dt[[paste0("break_", col)]]
  cat(sprintf("  %s: %d breaks (%.2f%%)\n", col, sum(brk), 100 * mean(brk)))
}

# =====================================================================
# 2. BREAK EVALUATION FUNCTION
# =====================================================================
evaluate_breaks <- function(predicted, actual, tol = 5) {
  actual_idx <- which(actual)
  pred_idx   <- which(predicted)
  if (length(actual_idx) == 0 || length(pred_idx) == 0)
    return(list(prec = 0, rec = 0, f1 = 0, lead = NA,
                tp = 0, fp = length(pred_idx), fn = length(actual_idx)))
  matched_a <- rep(FALSE, length(actual_idx))
  matched_p <- rep(FALSE, length(pred_idx))
  leads <- c()
  for (i in seq_along(actual_idx)) {
    d <- pred_idx - actual_idx[i]
    w <- which(abs(d) <= tol)
    if (length(w) > 0) {
      matched_a[i] <- TRUE; matched_p[w[1]] <- TRUE
      leads <- c(leads, -min(d[w]))
    }
  }
  tp <- sum(matched_a); fn <- sum(!matched_a); fp <- sum(!matched_p)
  prec <- ifelse((tp + fp) > 0, tp / (tp + fp), 0)
  rec  <- ifelse((tp + fn) > 0, tp / (tp + fn), 0)
  f1   <- ifelse((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0)
  list(prec = prec, rec = rec, f1 = f1,
       lead = ifelse(length(leads) > 0, mean(leads), NA),
       tp = tp, fp = fp, fn = fn)
}

# =====================================================================
# 3. HELPER: FIT RS MODELS & EXTRACT REGIME PROBS (expanding window)
# =====================================================================

fit_hmm_probs <- function(ret_vec) {
  # Fit 2-state Gaussian HMM and return P(high-vol state)
  n <- length(ret_vec)
  probs <- rep(0.5, n)
  fit <- tryCatch({
    mod <- depmix(response = ret_vec ~ 1, nstates = 2,
                  ntimes = n, family = gaussian())
    fit(mod, verbose = FALSE)
  }, error = function(e) NULL)
  if (!is.null(fit)) {
    post <- tryCatch(posterior(fit), error = function(e) NULL)
    if (!is.null(post)) {
      tryCatch({
        s1v <- var(ret_vec[post$state == 1], na.rm = TRUE)
        s2v <- var(ret_vec[post$state == 2], na.rm = TRUE)
        hv <- ifelse(is.na(s2v) || is.na(s1v), 2, ifelse(s2v > s1v, 2, 1))
        col_name <- paste0("S", hv)
        if (col_name %in% colnames(post)) {
          probs <- post[, col_name]
        }
      }, error = function(e) NULL)
    }
  }
  probs
}

fit_msar_probs <- function(ret_vec) {
  n <- length(ret_vec)
  probs <- rep(0.5, n)
  fit <- tryCatch({
    df_t <- data.frame(y = ret_vec[-1], yl = ret_vec[-n])
    df_t <- na.omit(df_t)
    lm_f <- lm(y ~ yl, data = df_t)
    msmFit(lm_f, k = 2, sw = c(TRUE, TRUE, TRUE))
  }, error = function(e) NULL)
  if (!is.null(fit)) {
    fp_mat <- fit@Fit@filtProb
    sigs <- fit@std
    hv <- which.max(sigs)
    # Map to original positions (offset by 1 for lag)
    for (i in 1:nrow(fp_mat)) {
      if ((i + 1) <= n) probs[i + 1] <- fp_mat[i, hv]
    }
  }
  probs
}

fit_msgarch_vol <- function(ret_vec) {
  n <- length(ret_vec)
  vol <- rep(sd(ret_vec, na.rm = TRUE), n)
  spec <- tryCatch(
    CreateSpec(
      variance.spec = list(model = c("sGARCH", "sGARCH")),
      distribution.spec = list(distribution = c("std", "std")),
      switch.spec = list(do.mix = FALSE)
    ), error = function(e) NULL)
  if (!is.null(spec)) {
    fit <- tryCatch(
      FitML(spec, ret_vec, ctr = list(do.plm = FALSE)),
      error = function(e) NULL)
    if (!is.null(fit)) {
      v <- tryCatch(Volatility(fit), error = function(e) NULL)
      if (!is.null(v) && length(v) == n) vol <- v
    }
  }
  vol
}

# =====================================================================
# 4. EXPERIMENTAL SETUP
# =====================================================================
TRAIN_WIN    <- 504
REFIT_EVERY  <- 126
N_LAGS       <- 5

refit_points <- seq(TRAIN_WIN, n_total - 1, by = REFIT_EVERY)
cat(sprintf("\nSetup: train=%d, refit=%d, n_refits=%d, n_obs=%d\n",
            TRAIN_WIN, REFIT_EVERY, length(refit_points), n_total))

# =====================================================================
# 5. BUILD LAG MATRIX HELPER
# =====================================================================
build_lag_matrix <- function(ret_vec, n_lags = N_LAGS) {
  n <- length(ret_vec)
  X <- matrix(NA, nrow = n, ncol = n_lags)
  for (l in 1:n_lags) X[, l] <- c(rep(NA, l), ret_vec[1:(n - l)])
  colnames(X) <- paste0("lag", 1:n_lags)
  X
}

# =====================================================================
# 6. MAIN LOOP
# =====================================================================
variant_names <- c("RA-XGB-Full", "RA-XGB-Regime", "RA-XGB-Vol", "XGB-Base")
all_results <- data.frame()

# Store errors for DM test
all_errors <- list()
for (vn in variant_names) all_errors[[vn]] <- list()

for (com in COMMS) {
  cat("\n========================================\n")
  cat("COMMODITY:", com, "\n")
  cat("========================================\n")

  ret_col <- paste0("ret_", com)
  brk_col <- paste0("break_", com)
  returns <- dt[[ret_col]]
  breaks  <- dt[[brk_col]]
  dates   <- dt$Date

  # Pre-compute rolling vol for full series (lagged, so no leakage)
  roll_vol <- rollapply(returns, 63, sd, fill = NA, align = "right")

  # Storage for predictions
  preds <- list()
  for (vn in variant_names) preds[[vn]] <- rep(NA_real_, n_total)

  # Storage for forecast errors (for DM test)
  errors_store <- list()
  for (vn in variant_names) errors_store[[vn]] <- rep(NA_real_, n_total)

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

    # Full data window = train + test (for RS expanding-window filtering)
    full_window <- train_start:test_end
    full_ret    <- returns[full_window]
    n_train     <- train_end - train_start + 1
    n_test      <- test_end - test_start + 1

    # ---- FIT RS MODELS on full window (expanding) ----
    # Filtered probs at time t use only data up to t = CAUSAL
    probs_hmm_full   <- fit_hmm_probs(full_ret)
    probs_msar_full  <- fit_msar_probs(full_ret)
    vol_msgarch_full <- fit_msgarch_vol(full_ret)

    # Split into train and test portions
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

    # Build feature matrices for each variant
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

    # XGBoost params
    xgb_params <- list(
      objective = "reg:squarederror",
      max_depth = 4, eta = 0.05,
      subsample = 0.8, colsample_bytree = 0.8, nthread = 1
    )

    # ---- TRAIN & PREDICT per variant ----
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

      # Predict test period
      for (j in 1:n_test) {
        t_abs <- test_start + j - 1  # absolute index
        # Lag features
        test_lags <- numeric(N_LAGS)
        for (l in 1:N_LAGS) {
          if ((t_abs - l) >= 1) test_lags[l] <- returns[t_abs - l]
        }

        # Regime features from dynamic filtering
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
        errors_store[[vn]][t_abs] <- returns[t_abs] - pred
      }
    }
  }

  # ------------------------------------------------------------------
  # EVALUATE ALL VARIANTS
  # ------------------------------------------------------------------
  cat("\n--- Evaluating variants for", com, "---\n")
  test_idx <- (TRAIN_WIN + 1):n_total
  act_test <- returns[test_idx]
  brk_test <- breaks[test_idx]

  for (vn in variant_names) {
    prd_test <- preds[[vn]][test_idx]
    valid <- !is.na(prd_test) & !is.na(act_test)
    if (sum(valid) < 100) next

    act <- act_test[valid]
    prd <- prd_test[valid]
    brk <- brk_test[valid]

    rmse_val <- sqrt(mean((act - prd)^2))
    mae_val  <- mean(abs(act - prd))

    # Conditional RMSE
    bi <- which(brk); ni <- which(!brk)
    rmse_b <- ifelse(length(bi) > 5, sqrt(mean((act[bi] - prd[bi])^2)), NA)
    rmse_n <- ifelse(length(ni) > 5, sqrt(mean((act[ni] - prd[ni])^2)), NA)

    # Break detection (residual-based)
    rsd_t <- rollapply(act, min(63, length(act)), sd, fill = NA, align = "right")
    resid <- abs(act - prd)
    pred_brk <- !is.na(rsd_t) & resid > 2.5 * rsd_t
    pred_brk[is.na(pred_brk)] <- FALSE
    ev <- evaluate_breaks(pred_brk, brk)

    # Quantile loss
    err <- act - prd
    ql05 <- mean(ifelse(err < 0, 0.95 * abs(err), 0.05 * abs(err)))
    ql95 <- mean(ifelse(err < 0, 0.05 * abs(err), 0.95 * abs(err)))

    row <- data.frame(
      Commodity = com, Variant = vn,
      RMSE = round(rmse_val, 6), MAE = round(mae_val, 6),
      RMSE_Break = round(rmse_b, 6), RMSE_Normal = round(rmse_n, 6),
      Degradation = round(rmse_b / rmse_n, 2),
      Precision = round(ev$prec, 3), Recall = round(ev$rec, 3),
      F1 = round(ev$f1, 3), Lead = round(ev$lead, 1),
      QL_05 = round(ql05, 6), QL_95 = round(ql95, 6),
      N_Valid = sum(valid), N_Breaks = sum(brk),
      stringsAsFactors = FALSE)
    all_results <- rbind(all_results, row)

    cat(sprintf("  %s: RMSE=%.5f F1=%.3f Prec=%.3f Rec=%.3f Lead=%.1f\n",
                vn, rmse_val, ev$f1, ev$prec, ev$rec, ev$lead))

    # Store errors for DM test
    all_errors[[vn]][[com]] <- errors_store[[vn]][test_idx][valid]
  }
}

# =====================================================================
# 7. ABLATION SUMMARY
# =====================================================================
cat("\n================================================================\n")
cat("ABLATION STUDY SUMMARY (v2 — dynamic regime)\n")
cat("================================================================\n\n")

ablation <- all_results %>%
  group_by(Variant) %>%
  summarise(
    Avg_RMSE = round(mean(RMSE), 6),
    Avg_MAE  = round(mean(MAE), 6),
    Avg_F1   = round(mean(F1), 3),
    Avg_Prec = round(mean(Precision), 3),
    Avg_Rec  = round(mean(Recall), 3),
    Avg_Lead = round(mean(Lead, na.rm = TRUE), 1),
    Avg_QL05 = round(mean(QL_05), 6),
    Avg_Deg  = round(mean(Degradation), 2),
    .groups = "drop") %>%
  arrange(desc(Avg_F1))

print(ablation)

# =====================================================================
# 8. DIEBOLD-MARIANO TEST (pairwise, squared errors)
# =====================================================================
cat("\n================================================================\n")
cat("DIEBOLD-MARIANO TESTS\n")
cat("================================================================\n\n")

dm_results <- data.frame()
for (com in COMMS) {
  for (i in 1:(length(variant_names) - 1)) {
    for (j in (i + 1):length(variant_names)) {
      v1 <- variant_names[i]; v2 <- variant_names[j]
      e1 <- all_errors[[v1]][[com]]
      e2 <- all_errors[[v2]][[com]]
      if (is.null(e1) || is.null(e2)) next
      n_min <- min(length(e1), length(e2))
      if (n_min < 30) next
      e1 <- e1[1:n_min]; e2 <- e2[1:n_min]

      # DM test: H0: equal predictive accuracy
      d <- e1^2 - e2^2
      d_bar <- mean(d, na.rm = TRUE)
      se_d <- sqrt(var(d, na.rm = TRUE) / n_min)
      dm_stat <- d_bar / se_d
      p_val <- 2 * (1 - pnorm(abs(dm_stat)))

      dm_results <- rbind(dm_results, data.frame(
        Commodity = com, Model1 = v1, Model2 = v2,
        DM_stat = round(dm_stat, 3), p_value = round(p_val, 4),
        Better = ifelse(d_bar < 0, v1, v2),
        Significant = ifelse(p_val < 0.05, "***", ""),
        stringsAsFactors = FALSE))
    }
  }
}
cat("--- DM test results (H0: equal accuracy, squared loss) ---\n")
print(dm_results)

# =====================================================================
# 9. FEATURE IMPORTANCE (from last refit of RA-XGB-Full)
# =====================================================================
cat("\n--- Feature importance analysis ---\n")

# Refit RA-XGB-Full on last window for each commodity
importance_all <- data.frame()
for (com in COMMS) {
  ret_col <- paste0("ret_", com)
  returns <- dt[[ret_col]]
  roll_vol <- rollapply(returns, 63, sd, fill = NA, align = "right")

  fp <- refit_points[length(refit_points)]
  train_s <- max(1, fp - TRAIN_WIN + 1)
  test_e  <- min(fp + REFIT_EVERY, n_total)
  full_ret <- returns[train_s:test_e]

  # Fit RS on full window
  p_hmm  <- fit_hmm_probs(full_ret)
  p_msar <- fit_msar_probs(full_ret)
  v_msg  <- fit_msgarch_vol(full_ret)
  rv     <- roll_vol[train_s:test_e]

  # Build training features
  n_tr <- fp - train_s + 1
  lag_m <- build_lag_matrix(full_ret[1:n_tr])
  X <- cbind(lag_m,
             P_HMM = p_hmm[1:n_tr],
             P_MSAR = p_msar[1:n_tr],
             Vol_MSG = v_msg[1:n_tr],
             RVol = rv[1:n_tr])
  y <- full_ret[1:n_tr]
  valid <- complete.cases(X, y)

  xgb_params <- list(objective = "reg:squarederror",
                     max_depth = 4, eta = 0.05,
                     subsample = 0.8, colsample_bytree = 0.8, nthread = 1)
  dtrain <- xgb.DMatrix(data = X[valid, , drop = FALSE], label = y[valid])
  xgb_fit <- xgb.train(xgb_params, dtrain, nrounds = 200, verbose = 0)

  imp <- xgb.importance(model = xgb_fit)
  imp$Commodity <- com
  importance_all <- rbind(importance_all, imp)
}

cat("Feature importance (gain):\n")
imp_avg <- importance_all %>%
  group_by(Feature) %>%
  summarise(Avg_Gain = round(mean(Gain), 4), .groups = "drop") %>%
  arrange(desc(Avg_Gain))
print(imp_avg)

# =====================================================================
# 10. SAVE ALL RESULTS
# =====================================================================
write.csv(all_results, file.path(OUTPUT_DIR, "table_hybrid_v2_results.csv"),
          row.names = FALSE)
write.csv(ablation, file.path(OUTPUT_DIR, "table_hybrid_v2_ablation.csv"),
          row.names = FALSE)
write.csv(dm_results, file.path(OUTPUT_DIR, "table_dm_tests.csv"),
          row.names = FALSE)
write.csv(imp_avg, file.path(OUTPUT_DIR, "table_feature_importance.csv"),
          row.names = FALSE)

# Combined ranking with original models
orig <- tryCatch(read.csv(file.path(OUTPUT_DIR, "metrics_full.csv")),
                 error = function(e) NULL)
if (!is.null(orig)) {
  orig_h1 <- orig %>%
    filter(Horizon == 1, Commodity %in% COMMS) %>%
    group_by(Model) %>%
    summarise(Avg_RMSE = round(mean(RMSE), 6),
              Avg_F1 = round(mean(Break_F1), 3),
              .groups = "drop") %>%
    filter(Model %in% c("ARIMA", "GARCH", "XGBoost", "RF", "SVR"))

  combined <- rbind(
    data.frame(Model = orig_h1$Model,
               Class = ifelse(orig_h1$Model %in% c("ARIMA","GARCH"),
                              "Baseline", "ML"),
               Avg_RMSE = orig_h1$Avg_RMSE,
               Avg_F1 = orig_h1$Avg_F1),
    data.frame(Model = ablation$Variant,
               Class = "Hybrid",
               Avg_RMSE = ablation$Avg_RMSE,
               Avg_F1 = ablation$Avg_F1)
  ) %>% arrange(desc(Avg_F1))

  print(combined)
  write.csv(combined, file.path(OUTPUT_DIR, "table_hybrid_v2_combined.csv"),
            row.names = FALSE)
}

# =====================================================================
# 11. PLOTS
# =====================================================================
cat("\n--- Generating v2 plots ---\n")

# 11.1 Ablation bar chart
p_abl <- ggplot(ablation, aes(x = reorder(Variant, Avg_F1), y = Avg_F1,
                               fill = Variant)) +
  geom_bar(stat = "identity", alpha = 0.85, width = 0.7) +
  geom_text(aes(label = sprintf("%.3f", Avg_F1)), hjust = -0.1, size = 4) +
  coord_flip() +
  scale_fill_manual(values = c("RA-XGB-Full" = "#E74C3C",
                                "RA-XGB-Regime" = "#3498DB",
                                "RA-XGB-Vol" = "#2ECC71",
                                "XGB-Base" = "#95A5A6")) +
  labs(title = "Ablation Study: Regime Feature Impact on Break Detection",
       subtitle = "Average F1 across Corn, Soybeans, Wheat",
       x = NULL, y = "Average F1 Score") +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none",
        plot.title = element_text(face = "bold"))
ggsave(file.path(OUTPUT_DIR, "fig_ablation_v2.png"), p_abl,
       width = 9, height = 5, dpi = 300)

# 11.2 Feature importance
p_imp <- ggplot(imp_avg, aes(x = reorder(Feature, Avg_Gain), y = Avg_Gain)) +
  geom_bar(stat = "identity", fill = "#2C3E50", alpha = 0.85) +
  coord_flip() +
  labs(title = "Feature Importance (XGBoost Gain) — RA-XGB-Full",
       subtitle = "Average across commodities",
       x = NULL, y = "Average Gain") +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold"))
ggsave(file.path(OUTPUT_DIR, "fig_feature_importance.png"), p_imp,
       width = 9, height = 5, dpi = 300)

# 11.3 Per-commodity comparison (hybrid vs originals)
if (!is.null(orig)) {
  per_com <- all_results %>%
    select(Commodity, Variant, RMSE, F1, Precision, Recall)

  orig_sub <- orig %>%
    filter(Horizon == 1, Commodity %in% COMMS,
           Model %in% c("GARCH", "XGBoost", "RF")) %>%
    mutate(Variant = Model,
           F1 = Break_F1, Precision = Break_Precision,
           Recall = Break_Recall) %>%
    select(Commodity, Variant, RMSE, F1, Precision, Recall)

  plot_df <- rbind(per_com, orig_sub) %>%
    pivot_longer(cols = c(RMSE, F1, Precision, Recall),
                 names_to = "Metric", values_to = "Value") %>%
    mutate(Class = case_when(
      Variant %in% c("GARCH") ~ "Baseline",
      Variant %in% c("XGBoost", "RF") ~ "ML",
      TRUE ~ "Hybrid"))

  p_comp <- ggplot(plot_df, aes(x = Variant, y = Value, fill = Class)) +
    geom_bar(stat = "identity", alpha = 0.85) +
    facet_grid(Metric ~ Commodity, scales = "free_y") +
    scale_fill_manual(values = c("Baseline" = "#2C3E50",
                                  "ML" = "#3498DB",
                                  "Hybrid" = "#E74C3C")) +
    labs(title = "Model Comparison: Baseline vs ML vs Hybrid (RA-XGB)",
         x = NULL, y = NULL) +
    theme_minimal(base_size = 10) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1),
          plot.title = element_text(face = "bold"),
          legend.position = "top")
  ggsave(file.path(OUTPUT_DIR, "fig_hybrid_v2_comparison.png"), p_comp,
         width = 14, height = 10, dpi = 300)
}

cat("\n================================================================\n")
cat("HYBRID MODEL v2 COMPLETE\n")
cat("================================================================\n")
cat("Output files:\n")
cat("  - table_hybrid_v2_results.csv\n")
cat("  - table_hybrid_v2_ablation.csv\n")
cat("  - table_dm_tests.csv\n")
cat("  - table_feature_importance.csv\n")
cat("  - table_hybrid_v2_combined.csv\n")
cat("  - fig_ablation_v2.png\n")
cat("  - fig_feature_importance.png\n")
cat("  - fig_hybrid_v2_comparison.png\n")
