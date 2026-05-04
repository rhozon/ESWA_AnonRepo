########################################################################
# moe_model.R — Mixture-of-Experts with Markov Gating
#
# Instead of feeding regime probabilities as features (RA-XGB approach),
# this script uses P(regime) as a gating mechanism to combine
# specialized expert models per regime.
#
# Architecture:
#   ŷ_MoE = (1 - g_t) × Expert_Low(x_t) + g_t × Expert_High(x_t)
#
# Where g_t = P(high-vol | y_1:t) from HMM/MSAR filtered probabilities.
#
# Variants (6 MoE + 2 baselines):
#   MoE-Hard-HMM, MoE-Hard-MSAR, MoE-Hard-Avg   (hard regime assignment)
#   MoE-Soft-HMM, MoE-Soft-MSAR, MoE-Soft-Avg   (sample-weighted training)
#   XGB-Base (lags only), RA-XGB-Full (lags + regime features)
#
# Sources utils.R for shared functions.
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

cat("================================================================\n")
cat("MIXTURE-OF-EXPERTS WITH MARKOV GATING\n")
cat("================================================================\n\n")

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
TRAIN_WIN       <- 504
REFIT_EVERY     <- 126
MIN_EXPERT_OBS  <- 30
CALIB_FRAC      <- 0.2
KAPPA_VALS      <- c(2.0, 2.5, 3.0)
CONFORMAL_ALPHAS <- c(0.05, 0.15)

GATE_TYPES <- c("HMM", "MSAR", "Avg")
MOE_MODES  <- c("Hard", "Soft")

# Build variant names
moe_variants <- expand.grid(Mode = MOE_MODES, Gate = GATE_TYPES,
                            stringsAsFactors = FALSE)
moe_variants$Name <- paste0("MoE-", moe_variants$Mode, "-", moe_variants$Gate)
baseline_names <- c("XGB-Base", "RA-XGB-Full")
all_variant_names <- c(moe_variants$Name, baseline_names)

cat("Variants:", paste(all_variant_names, collapse = ", "), "\n")

# =====================================================================
# 2. MOE CORE FUNCTIONS
# =====================================================================

compute_gate <- function(p_hmm, p_msar, gate_type) {
  switch(gate_type,
    "HMM"  = p_hmm,
    "MSAR" = p_msar,
    "Avg"  = (p_hmm + p_msar) / 2,
    stop("Unknown gate_type: ", gate_type)
  )
}

train_experts_hard <- function(X_train, y_train, p_vol, xgb_params,
                               threshold = 0.5) {
  # Split training data by regime
  idx_high <- which(p_vol >= threshold)
  idx_low  <- which(p_vol < threshold)

  expert_low  <- NULL
  expert_high <- NULL
  n_low  <- length(idx_low)
  n_high <- length(idx_high)

  # Train low-vol expert
  if (n_low >= MIN_EXPERT_OBS) {
    valid <- complete.cases(X_train[idx_low, , drop = FALSE], y_train[idx_low])
    valid_idx <- idx_low[valid]
    if (length(valid_idx) >= MIN_EXPERT_OBS) {
      d_low <- xgb.DMatrix(data = X_train[valid_idx, , drop = FALSE],
                            label = y_train[valid_idx])
      expert_low <- tryCatch(
        xgb.train(xgb_params, d_low, nrounds = 200, verbose = 0),
        error = function(e) NULL)
    }
  }

  # Train high-vol expert (more regularization)
  if (n_high >= MIN_EXPERT_OBS) {
    params_high <- xgb_params
    params_high$max_depth <- 3
    params_high$min_child_weight <- 5
    valid <- complete.cases(X_train[idx_high, , drop = FALSE], y_train[idx_high])
    valid_idx <- idx_high[valid]
    if (length(valid_idx) >= MIN_EXPERT_OBS) {
      d_high <- xgb.DMatrix(data = X_train[valid_idx, , drop = FALSE],
                             label = y_train[valid_idx])
      expert_high <- tryCatch(
        xgb.train(params_high, d_high, nrounds = 150, verbose = 0),
        error = function(e) NULL)
    }
  }

  list(expert_low = expert_low, expert_high = expert_high,
       n_low = n_low, n_high = n_high)
}

train_experts_soft <- function(X_train, y_train, p_vol, xgb_params) {
  # Both experts train on ALL data, with different sample weights
  valid <- complete.cases(X_train, y_train)
  if (sum(valid) < MIN_EXPERT_OBS)
    return(list(expert_low = NULL, expert_high = NULL,
                n_low = NA, n_high = NA))

  X_v <- X_train[valid, , drop = FALSE]
  y_v <- y_train[valid]
  p_v <- pmax(pmin(p_vol[valid], 0.99), 0.01)  # clip to [0.01, 0.99]

  # Expert-Low: weighted by 1 - P(vol)
  d_low <- xgb.DMatrix(data = X_v, label = y_v, weight = 1 - p_v)
  expert_low <- tryCatch(
    xgb.train(xgb_params, d_low, nrounds = 200, verbose = 0),
    error = function(e) NULL)

  # Expert-High: weighted by P(vol), more regularization
  params_high <- xgb_params
  params_high$max_depth <- 3
  params_high$min_child_weight <- 5
  d_high <- xgb.DMatrix(data = X_v, label = y_v, weight = p_v)
  expert_high <- tryCatch(
    xgb.train(params_high, d_high, nrounds = 150, verbose = 0),
    error = function(e) NULL)

  eff_low  <- sum(1 - p_v)
  eff_high <- sum(p_v)

  list(expert_low = expert_low, expert_high = expert_high,
       n_low = round(eff_low), n_high = round(eff_high))
}

predict_moe <- function(expert_low, expert_high, x_test, p_vol_t,
                         mode, fallback_pred) {
  # Fallback if either expert is NULL
  if (is.null(expert_low) && is.null(expert_high)) return(fallback_pred)

  x_mat <- matrix(x_test, nrow = 1)

  pred_low <- if (!is.null(expert_low)) {
    tryCatch(predict(expert_low, x_mat), error = function(e) fallback_pred)
  } else fallback_pred

  pred_high <- if (!is.null(expert_high)) {
    tryCatch(predict(expert_high, x_mat), error = function(e) fallback_pred)
  } else fallback_pred

  if (mode == "Hard") {
    ifelse(p_vol_t >= 0.5, pred_high, pred_low)
  } else {
    # Soft: weighted combination
    (1 - p_vol_t) * pred_low + p_vol_t * pred_high
  }
}

# =====================================================================
# 3. LOAD DATA
# =====================================================================
dt <- load_and_prepare_data()
n_total <- nrow(dt)

cat("\nBreak frequencies (composite):\n")
for (col in COMMS) {
  brk <- dt[[paste0("break_", col)]]
  cat(sprintf("  %s: %d breaks (%.2f%%)\n", col, sum(brk), 100 * mean(brk)))
}

refit_points <- seq(TRAIN_WIN, n_total - 1, by = REFIT_EVERY)
cat(sprintf("\nSetup: train=%d, refit=%d, n_refits=%d, n_obs=%d\n",
            TRAIN_WIN, REFIT_EVERY, length(refit_points), n_total))

xgb_params <- default_xgb_params()

# =====================================================================
# 4. MAIN WALK-FORWARD LOOP
# =====================================================================
all_results    <- data.frame()
all_errors     <- list()
expert_info_df <- data.frame()

for (vn in all_variant_names) all_errors[[vn]] <- list()

for (com in COMMS) {
  cat("\n========================================\n")
  cat("COMMODITY:", com, "\n")
  cat("========================================\n")

  ret_col <- paste0("ret_", com)
  brk_col <- paste0("break_", com)
  returns <- dt[[ret_col]]
  breaks  <- dt[[brk_col]]
  dates   <- dt$Date

  roll_vol <- rollapply(returns, ROLLING_WINDOW, sd, fill = NA, align = "right")

  # Initialize prediction storage
  preds <- list()
  for (vn in all_variant_names) preds[[vn]] <- rep(NA_real_, n_total)

  # Store regime probs for detection
  p_hmm_all  <- rep(NA_real_, n_total)
  p_msar_all <- rep(NA_real_, n_total)

  # Conformal quantiles per variant per alpha
  conf_q <- list()
  for (vn in all_variant_names) {
    conf_q[[vn]] <- list()
    for (a in CONFORMAL_ALPHAS) conf_q[[vn]][[as.character(a)]] <- rep(NA_real_, n_total)
  }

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

    full_window <- train_start:test_end
    full_ret    <- returns[full_window]
    n_train     <- train_end - train_start + 1
    n_test      <- test_end - test_start + 1

    # ---- FIT RS MODELS ONCE (expanding window, causal) ----
    probs_hmm_full   <- fit_hmm_probs(full_ret)
    probs_msar_full  <- fit_msar_probs(full_ret)
    vol_msgarch_full <- fit_msgarch_vol(full_ret)

    p_hmm_train   <- probs_hmm_full[1:n_train]
    p_hmm_test    <- probs_hmm_full[(n_train + 1):(n_train + n_test)]

    p_msar_train  <- probs_msar_full[1:n_train]
    p_msar_test   <- probs_msar_full[(n_train + 1):(n_train + n_test)]

    v_msg_train   <- vol_msgarch_full[1:n_train]
    v_msg_test    <- vol_msgarch_full[(n_train + 1):(n_train + n_test)]

    rv_train      <- roll_vol[train_start:train_end]
    rv_test       <- roll_vol[test_start:test_end]

    # Store regime probs for later detection evaluation
    p_hmm_all[test_start:test_end]  <- p_hmm_test
    p_msar_all[test_start:test_end] <- p_msar_test

    # ---- BUILD FEATURES ----
    train_ret <- returns[train_start:train_end]
    lag_train <- build_lag_matrix(train_ret)  # lags only for MoE experts

    # RA-XGB-Full features (lags + regime)
    X_full <- cbind(lag_train, P_HMM = p_hmm_train, P_MSAR = p_msar_train,
                    Vol_MSG = v_msg_train, RVol = rv_train)

    y_train_vec <- train_ret

    # ---- CONFORMAL SPLIT (proper / calibration) ----
    n_calib  <- max(30, floor(n_train * CALIB_FRAC))
    n_proper <- n_train - n_calib
    proper_idx <- 1:n_proper
    calib_idx  <- (n_proper + 1):n_train

    # ---- TRAIN BASELINES ONCE on proper set ----
    # XGB-Base (lags only)
    valid_base <- complete.cases(lag_train[proper_idx, ], y_train_vec[proper_idx])
    valid_base_idx <- proper_idx[valid_base]
    xgb_base_model <- NULL
    if (length(valid_base_idx) >= 50) {
      d_base <- xgb.DMatrix(data = lag_train[valid_base_idx, , drop = FALSE],
                             label = y_train_vec[valid_base_idx])
      xgb_base_model <- tryCatch(
        xgb.train(xgb_params, d_base, nrounds = 200, verbose = 0),
        error = function(e) NULL)
    }

    # RA-XGB-Full (lags + regime features)
    valid_full <- complete.cases(X_full[proper_idx, ], y_train_vec[proper_idx])
    valid_full_idx <- proper_idx[valid_full]
    xgb_full_model <- NULL
    if (length(valid_full_idx) >= 50) {
      d_full <- xgb.DMatrix(data = X_full[valid_full_idx, , drop = FALSE],
                             label = y_train_vec[valid_full_idx])
      xgb_full_model <- tryCatch(
        xgb.train(xgb_params, d_full, nrounds = 200, verbose = 0),
        error = function(e) NULL)
    }

    fallback_pred <- mean(y_train_vec[proper_idx], na.rm = TRUE)

    # ---- TRAIN MOE EXPERTS for each (mode, gate) ----
    experts_cache <- list()

    for (row_i in 1:nrow(moe_variants)) {
      mode_i <- moe_variants$Mode[row_i]
      gate_i <- moe_variants$Gate[row_i]
      vn_i   <- moe_variants$Name[row_i]

      p_vol_train <- compute_gate(p_hmm_train, p_msar_train, gate_i)

      if (mode_i == "Hard") {
        experts <- train_experts_hard(lag_train[proper_idx, , drop = FALSE],
                                       y_train_vec[proper_idx],
                                       p_vol_train[proper_idx], xgb_params)
      } else {
        experts <- train_experts_soft(lag_train[proper_idx, , drop = FALSE],
                                       y_train_vec[proper_idx],
                                       p_vol_train[proper_idx], xgb_params)
      }

      experts_cache[[vn_i]] <- experts

      # Record expert info
      expert_info_df <- rbind(expert_info_df, data.frame(
        Commodity = com, Variant = vn_i, Refit = ri,
        N_Low = experts$n_low, N_High = experts$n_high,
        Expert_Low_OK = !is.null(experts$expert_low),
        Expert_High_OK = !is.null(experts$expert_high),
        stringsAsFactors = FALSE))
    }

    # ---- CALIBRATION: compute conformal scores ----
    calib_scores <- list()
    for (vn in all_variant_names) calib_scores[[vn]] <- c()

    for (ci in calib_idx) {
      t_abs_c <- train_start + ci - 1
      if (is.na(y_train_vec[ci])) next

      # Build calib features (lags from returns history)
      test_lags_c <- numeric(N_LAGS)
      for (l in 1:N_LAGS) {
        if ((t_abs_c - l) >= 1) test_lags_c[l] <- returns[t_abs_c - l]
      }
      if (any(is.na(test_lags_c))) next

      # MoE predictions on calibration
      for (row_i in 1:nrow(moe_variants)) {
        vn_i   <- moe_variants$Name[row_i]
        mode_i <- moe_variants$Mode[row_i]
        gate_i <- moe_variants$Gate[row_i]
        p_vol_ci <- compute_gate(p_hmm_train[ci], p_msar_train[ci], gate_i)
        experts <- experts_cache[[vn_i]]
        pred_ci <- predict_moe(experts$expert_low, experts$expert_high,
                               test_lags_c, p_vol_ci, mode_i, fallback_pred)
        calib_scores[[vn_i]] <- c(calib_scores[[vn_i]],
                                   abs(y_train_vec[ci] - pred_ci))
      }

      # XGB-Base on calibration
      if (!is.null(xgb_base_model)) {
        pred_base_c <- tryCatch(
          predict(xgb_base_model, matrix(test_lags_c, nrow = 1)),
          error = function(e) fallback_pred)
        calib_scores[["XGB-Base"]] <- c(calib_scores[["XGB-Base"]],
                                         abs(y_train_vec[ci] - pred_base_c))
      }

      # RA-XGB-Full on calibration
      if (!is.null(xgb_full_model)) {
        full_feat_c <- c(test_lags_c,
                         ifelse(is.na(p_hmm_train[ci]), 0.5, p_hmm_train[ci]),
                         ifelse(is.na(p_msar_train[ci]), 0.5, p_msar_train[ci]),
                         ifelse(is.na(v_msg_train[ci]), sd(train_ret, na.rm = TRUE), v_msg_train[ci]),
                         ifelse(is.na(rv_train[ci]), sd(train_ret, na.rm = TRUE), rv_train[ci]))
        pred_full_c <- tryCatch(
          predict(xgb_full_model, matrix(full_feat_c, nrow = 1)),
          error = function(e) fallback_pred)
        calib_scores[["RA-XGB-Full"]] <- c(calib_scores[["RA-XGB-Full"]],
                                            abs(y_train_vec[ci] - pred_full_c))
      }
    }

    # Compute conformal quantiles
    conf_quantiles <- list()
    for (vn in all_variant_names) {
      conf_quantiles[[vn]] <- list()
      if (length(calib_scores[[vn]]) >= 10) {
        for (a in CONFORMAL_ALPHAS) {
          n_cal <- length(calib_scores[[vn]])
          q_level <- ceiling((n_cal + 1) * (1 - a)) / n_cal
          q_level <- min(q_level, 1.0)
          conf_quantiles[[vn]][[as.character(a)]] <-
            quantile(calib_scores[[vn]], probs = q_level, na.rm = TRUE)
        }
      }
    }

    # ---- TEST PREDICTIONS ----
    for (j in 1:n_test) {
      t_abs <- test_start + j - 1

      # Build test lag features
      test_lags <- numeric(N_LAGS)
      for (l in 1:N_LAGS) {
        if ((t_abs - l) >= 1) test_lags[l] <- returns[t_abs - l]
      }

      p_hmm_t  <- ifelse(is.na(p_hmm_test[j]), 0.5, p_hmm_test[j])
      p_msar_t <- ifelse(is.na(p_msar_test[j]), 0.5, p_msar_test[j])

      # MoE variants
      for (row_i in 1:nrow(moe_variants)) {
        vn_i   <- moe_variants$Name[row_i]
        mode_i <- moe_variants$Mode[row_i]
        gate_i <- moe_variants$Gate[row_i]
        p_vol_t <- compute_gate(p_hmm_t, p_msar_t, gate_i)
        experts <- experts_cache[[vn_i]]
        preds[[vn_i]][t_abs] <- predict_moe(
          experts$expert_low, experts$expert_high,
          test_lags, p_vol_t, mode_i, fallback_pred)
      }

      # XGB-Base
      if (!is.null(xgb_base_model)) {
        preds[["XGB-Base"]][t_abs] <- tryCatch(
          predict(xgb_base_model, matrix(test_lags, nrow = 1)),
          error = function(e) fallback_pred)
      }

      # RA-XGB-Full
      if (!is.null(xgb_full_model)) {
        full_feat <- c(test_lags, p_hmm_t, p_msar_t,
                       ifelse(is.na(v_msg_test[j]), sd(train_ret, na.rm = TRUE),
                              v_msg_test[j]),
                       ifelse(is.na(rv_test[j]), sd(train_ret, na.rm = TRUE),
                              rv_test[j]))
        preds[["RA-XGB-Full"]][t_abs] <- tryCatch(
          predict(xgb_full_model, matrix(full_feat, nrow = 1)),
          error = function(e) fallback_pred)
      }

      # Store conformal quantiles for test period
      for (vn in all_variant_names) {
        for (a in CONFORMAL_ALPHAS) {
          a_str <- as.character(a)
          if (!is.null(conf_quantiles[[vn]][[a_str]])) {
            conf_q[[vn]][[a_str]][t_abs] <- conf_quantiles[[vn]][[a_str]]
          }
        }
      }
    }
  }

  # ================================================================
  # EVALUATE ALL VARIANTS
  # ================================================================
  cat("\n--- Evaluating variants for", com, "---\n")
  test_idx <- (TRAIN_WIN + 1):n_total
  act_test <- returns[test_idx]
  brk_test <- breaks[test_idx]

  for (vn in all_variant_names) {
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

    # --- Detection 1: Residual-based ---
    rsd_t <- rollapply(act, min(63, length(act)), sd, fill = NA, align = "right")
    resid_abs <- abs(act - prd)
    for (kp in KAPPA_VALS) {
      pred_brk <- !is.na(rsd_t) & resid_abs > kp * rsd_t
      pred_brk[is.na(pred_brk)] <- FALSE
      ev <- evaluate_breaks(pred_brk, brk)
      all_results <- rbind(all_results, data.frame(
        Commodity = com, Variant = vn,
        Detection = paste0("Residual-k", kp),
        RMSE = round(rmse_val, 6), MAE = round(mae_val, 6),
        RMSE_Break = round(rmse_b, 6), RMSE_Normal = round(rmse_n, 6),
        Precision = round(ev$prec, 3), Recall = round(ev$rec, 3),
        F1 = round(ev$f1, 3), Lead = round(ev$lead, 1),
        N_Valid = sum(valid), stringsAsFactors = FALSE))
    }

    # --- Detection 2: Adaptive threshold ---
    # Compute RMSE of XGB-Base for ratio
    prd_base_test <- preds[["XGB-Base"]][test_idx]
    valid_base <- !is.na(prd_base_test) & !is.na(act_test)
    rmse_base <- if (sum(valid_base) > 100) {
      sqrt(mean((act_test[valid_base] - prd_base_test[valid_base])^2))
    } else rmse_val

    ratio <- rmse_base / rmse_val
    for (kp in KAPPA_VALS) {
      pred_brk <- !is.na(rsd_t) & resid_abs > kp * rsd_t * ratio
      pred_brk[is.na(pred_brk)] <- FALSE
      ev <- evaluate_breaks(pred_brk, brk)
      all_results <- rbind(all_results, data.frame(
        Commodity = com, Variant = vn,
        Detection = paste0("Adaptive-k", kp),
        RMSE = round(rmse_val, 6), MAE = round(mae_val, 6),
        RMSE_Break = round(rmse_b, 6), RMSE_Normal = round(rmse_n, 6),
        Precision = round(ev$prec, 3), Recall = round(ev$rec, 3),
        F1 = round(ev$f1, 3), Lead = round(ev$lead, 1),
        N_Valid = sum(valid), stringsAsFactors = FALSE))
    }

    # --- Detection 3: Conformal ---
    for (a in CONFORMAL_ALPHAS) {
      a_str <- as.character(a)
      cq_test <- conf_q[[vn]][[a_str]][test_idx]
      cq_valid <- cq_test[valid]
      if (any(!is.na(cq_valid))) {
        pred_brk <- !is.na(cq_valid) & resid_abs > cq_valid
        pred_brk[is.na(pred_brk)] <- FALSE
        ev <- evaluate_breaks(pred_brk, brk)

        # Coverage
        in_interval <- resid_abs <= cq_valid
        coverage <- mean(in_interval[!is.na(cq_valid)])

        all_results <- rbind(all_results, data.frame(
          Commodity = com, Variant = vn,
          Detection = paste0("Conformal-a", a),
          RMSE = round(rmse_val, 6), MAE = round(mae_val, 6),
          RMSE_Break = round(rmse_b, 6), RMSE_Normal = round(rmse_n, 6),
          Precision = round(ev$prec, 3), Recall = round(ev$rec, 3),
          F1 = round(ev$f1, 3), Lead = round(ev$lead, 1),
          N_Valid = sum(valid), stringsAsFactors = FALSE))
      }
    }

    # --- Detection 4: Regime-probability ---
    p_hmm_valid  <- p_hmm_all[test_idx][valid]
    p_msar_valid <- p_msar_all[test_idx][valid]
    for (tau in c(0.3, 0.5, 0.7)) {
      for (src in c("HMM", "MSAR", "Avg")) {
        p_src <- compute_gate(p_hmm_valid, p_msar_valid, src)
        pred_brk <- !is.na(p_src) & p_src > tau
        pred_brk[is.na(pred_brk)] <- FALSE
        ev <- evaluate_breaks(pred_brk, brk)
        all_results <- rbind(all_results, data.frame(
          Commodity = com, Variant = vn,
          Detection = paste0("RegProb-", src, "-t", tau),
          RMSE = round(rmse_val, 6), MAE = round(mae_val, 6),
          RMSE_Break = round(rmse_b, 6), RMSE_Normal = round(rmse_n, 6),
          Precision = round(ev$prec, 3), Recall = round(ev$rec, 3),
          F1 = round(ev$f1, 3), Lead = round(ev$lead, 1),
          N_Valid = sum(valid), stringsAsFactors = FALSE))
      }
    }

    # Store errors for DM test
    all_errors[[vn]][[com]] <- (act - prd)

    cat(sprintf("  %s: RMSE=%.5f (Residual-k2.5) F1=%.3f\n",
                vn, rmse_val,
                {pred_brk_k25 <- !is.na(rsd_t) & resid_abs > 2.5 * rsd_t
                 pred_brk_k25[is.na(pred_brk_k25)] <- FALSE
                 evaluate_breaks(pred_brk_k25, brk)$f1}))
  }
}

# =====================================================================
# 5. SUMMARY TABLES
# =====================================================================
cat("\n================================================================\n")
cat("MOE SUMMARY (Residual k=2.5, averaged across commodities)\n")
cat("================================================================\n\n")

summary_res <- all_results %>%
  filter(Detection == "Residual-k2.5") %>%
  group_by(Variant) %>%
  summarise(
    Avg_RMSE = round(mean(RMSE), 6),
    Avg_MAE  = round(mean(MAE), 6),
    Avg_F1   = round(mean(F1), 3),
    Avg_Prec = round(mean(Precision), 3),
    Avg_Rec  = round(mean(Recall), 3),
    Avg_Lead = round(mean(Lead, na.rm = TRUE), 1),
    .groups = "drop") %>%
  arrange(desc(Avg_F1))

print(summary_res)

# Best detection per variant
best_detection <- all_results %>%
  group_by(Variant, Detection) %>%
  summarise(Avg_F1 = round(mean(F1), 3), .groups = "drop") %>%
  group_by(Variant) %>%
  slice_max(Avg_F1, n = 1) %>%
  arrange(desc(Avg_F1))

cat("\n--- Best detection method per variant ---\n")
print(best_detection)

# =====================================================================
# 6. DIEBOLD-MARIANO TESTS
# =====================================================================
cat("\n================================================================\n")
cat("DIEBOLD-MARIANO TESTS\n")
cat("================================================================\n\n")

dm_results <- data.frame()
for (com in COMMS) {
  for (i in 1:(length(all_variant_names) - 1)) {
    for (j in (i + 1):length(all_variant_names)) {
      v1 <- all_variant_names[i]; v2 <- all_variant_names[j]
      e1 <- all_errors[[v1]][[com]]
      e2 <- all_errors[[v2]][[com]]
      if (is.null(e1) || is.null(e2)) next
      n_min <- min(length(e1), length(e2))
      if (n_min < 30) next
      e1 <- e1[1:n_min]; e2 <- e2[1:n_min]

      d <- e1^2 - e2^2
      d_bar <- mean(d, na.rm = TRUE)
      se_d <- sqrt(var(d, na.rm = TRUE) / n_min)
      if (se_d == 0) next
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
cat("--- Key DM tests (MoE vs baselines) ---\n")
dm_key <- dm_results %>%
  filter(Model1 %in% moe_variants$Name | Model2 %in% moe_variants$Name) %>%
  filter(Model1 %in% baseline_names | Model2 %in% baseline_names)
print(dm_key)

# =====================================================================
# 7. FEATURE IMPORTANCE (per expert, last refit)
# =====================================================================
cat("\n--- Feature importance per expert ---\n")

importance_all <- data.frame()
# Pick best MoE variant (skip baselines)
moe_only <- summary_res %>% filter(grepl("^MoE-", Variant))
best_moe <- if (nrow(moe_only) > 0) moe_only$Variant[1] else "MoE-Soft-Avg"
cat("  Best MoE variant for feature importance:", best_moe, "\n")

for (com in COMMS) {
  ret_col <- paste0("ret_", com)
  returns_com <- dt[[ret_col]]
  rv_com <- rollapply(returns_com, ROLLING_WINDOW, sd, fill = NA, align = "right")

  fp <- refit_points[length(refit_points)]
  train_s <- max(1, fp - TRAIN_WIN + 1)
  test_e  <- min(fp + REFIT_EVERY, n_total)
  full_ret <- returns_com[train_s:test_e]
  n_tr <- fp - train_s + 1

  p_hmm  <- fit_hmm_probs(full_ret)
  p_msar <- fit_msar_probs(full_ret)

  lag_m <- build_lag_matrix(full_ret[1:n_tr])
  y_imp <- full_ret[1:n_tr]

  # Determine gate for best MoE variant
  best_parts <- strsplit(best_moe, "-")[[1]]
  best_mode <- best_parts[2]
  best_gate <- best_parts[3]

  p_vol <- compute_gate(p_hmm[1:n_tr], p_msar[1:n_tr], best_gate)

  if (best_mode == "Hard") {
    experts_imp <- train_experts_hard(lag_m, y_imp, p_vol, xgb_params)
  } else {
    experts_imp <- train_experts_soft(lag_m, y_imp, p_vol, xgb_params)
  }

  for (expert_name in c("expert_low", "expert_high")) {
    if (!is.null(experts_imp[[expert_name]])) {
      imp <- xgb.importance(model = experts_imp[[expert_name]])
      imp$Commodity <- com
      imp$Expert <- ifelse(expert_name == "expert_low", "Low-Vol", "High-Vol")
      importance_all <- rbind(importance_all, imp)
    }
  }
}

if (nrow(importance_all) > 0) {
  imp_summary <- importance_all %>%
    group_by(Expert, Feature) %>%
    summarise(Avg_Gain = round(mean(Gain), 4), .groups = "drop") %>%
    arrange(Expert, desc(Avg_Gain))
  print(imp_summary)
}

# =====================================================================
# 8. ROBUSTNESS: TRAINING WINDOWS
# =====================================================================
cat("\n================================================================\n")
cat("ROBUSTNESS ANALYSIS\n")
cat("================================================================\n\n")

cat("--- Training window sensitivity ---\n")
rob_windows <- data.frame()

for (tw in c(252, 504, 756)) {
  for (com in COMMS) {
    ret_col <- paste0("ret_", com)
    brk_col <- paste0("break_", com)
    returns_r <- dt[[ret_col]]
    breaks_r  <- dt[[brk_col]]
    rv_r <- rollapply(returns_r, ROLLING_WINDOW, sd, fill = NA, align = "right")

    rp <- seq(tw, n_total - 1, by = REFIT_EVERY)
    preds_r <- list()
    for (vn in c(best_moe, "XGB-Base")) preds_r[[vn]] <- rep(NA_real_, n_total)

    for (ri in seq_along(rp)) {
      fp <- rp[ri]
      ts <- max(1, fp - tw + 1)
      te <- fp
      tst <- fp + 1
      tse <- min(fp + REFIT_EVERY, n_total)
      if (tst > n_total) break

      fw <- ts:tse
      fr <- returns_r[fw]
      nt <- te - ts + 1
      ntt <- tse - tst + 1

      p_hmm_r  <- fit_hmm_probs(fr)
      p_msar_r <- fit_msar_probs(fr)

      lag_r <- build_lag_matrix(fr[1:nt])
      y_r   <- fr[1:nt]

      p_vol_r <- compute_gate(p_hmm_r[1:nt], p_msar_r[1:nt], best_gate)

      # Train best MoE
      if (best_mode == "Hard") {
        exp_r <- train_experts_hard(lag_r, y_r, p_vol_r, xgb_params)
      } else {
        exp_r <- train_experts_soft(lag_r, y_r, p_vol_r, xgb_params)
      }

      # Train XGB-Base
      valid_r <- complete.cases(lag_r, y_r)
      xgb_base_r <- NULL
      if (sum(valid_r) >= 50) {
        d_r <- xgb.DMatrix(data = lag_r[valid_r, , drop = FALSE],
                           label = y_r[valid_r])
        xgb_base_r <- tryCatch(
          xgb.train(xgb_params, d_r, nrounds = 200, verbose = 0),
          error = function(e) NULL)
      }

      fb <- mean(y_r, na.rm = TRUE)

      for (jj in 1:ntt) {
        ta <- tst + jj - 1
        tl <- numeric(N_LAGS)
        for (l in 1:N_LAGS) {
          if ((ta - l) >= 1) tl[l] <- returns_r[ta - l]
        }

        p_h <- ifelse(is.na(p_hmm_r[nt + jj]), 0.5, p_hmm_r[nt + jj])
        p_m <- ifelse(is.na(p_msar_r[nt + jj]), 0.5, p_msar_r[nt + jj])
        pv <- compute_gate(p_h, p_m, best_gate)

        preds_r[[best_moe]][ta] <- predict_moe(
          exp_r$expert_low, exp_r$expert_high, tl, pv, best_mode, fb)

        if (!is.null(xgb_base_r)) {
          preds_r[["XGB-Base"]][ta] <- tryCatch(
            predict(xgb_base_r, matrix(tl, nrow = 1)),
            error = function(e) fb)
        }
      }
    }

    # Evaluate
    ti <- (tw + 1):n_total
    for (vn in c(best_moe, "XGB-Base")) {
      pt <- preds_r[[vn]][ti]
      at <- returns_r[ti]
      bt <- breaks_r[ti]
      vld <- !is.na(pt) & !is.na(at)
      if (sum(vld) < 100) next
      rmse_r <- sqrt(mean((at[vld] - pt[vld])^2))
      rsd_r <- rollapply(at[vld], min(63, sum(vld)), sd, fill = NA, align = "right")
      res_r <- abs(at[vld] - pt[vld])
      pb_r <- !is.na(rsd_r) & res_r > 2.5 * rsd_r
      pb_r[is.na(pb_r)] <- FALSE
      ev_r <- evaluate_breaks(pb_r, bt[vld])
      rob_windows <- rbind(rob_windows, data.frame(
        Window = tw, Commodity = com, Variant = vn,
        RMSE = round(rmse_r, 6), F1 = round(ev_r$f1, 3),
        stringsAsFactors = FALSE))
    }
  }
}

rob_win_summary <- rob_windows %>%
  group_by(Window, Variant) %>%
  summarise(Avg_RMSE = round(mean(RMSE), 6),
            Avg_F1 = round(mean(F1), 3), .groups = "drop")
print(rob_win_summary)

# =====================================================================
# 9. SAVE ALL RESULTS
# =====================================================================
cat("\n--- Saving results ---\n")

write.csv(all_results, file.path(OUTPUT_DIR, "table_moe_main_results.csv"),
          row.names = FALSE)

write.csv(summary_res, file.path(OUTPUT_DIR, "table_moe_summary.csv"),
          row.names = FALSE)

write.csv(best_detection, file.path(OUTPUT_DIR, "table_moe_best_detection.csv"),
          row.names = FALSE)

write.csv(dm_results, file.path(OUTPUT_DIR, "table_moe_dm_tests.csv"),
          row.names = FALSE)

write.csv(expert_info_df, file.path(OUTPUT_DIR, "table_moe_expert_info.csv"),
          row.names = FALSE)

if (nrow(importance_all) > 0) {
  write.csv(imp_summary, file.path(OUTPUT_DIR, "table_moe_feature_importance.csv"),
            row.names = FALSE)
}

write.csv(rob_windows, file.path(OUTPUT_DIR, "table_moe_robustness_windows.csv"),
          row.names = FALSE)

# =====================================================================
# 10. PLOTS
# =====================================================================
cat("--- Generating plots ---\n")

# 10.1 Variant comparison bar chart (F1)
p1 <- ggplot(summary_res, aes(x = reorder(Variant, Avg_F1), y = Avg_F1)) +
  geom_col(aes(fill = ifelse(Variant %in% baseline_names, "Baseline", "MoE")),
           width = 0.7) +
  scale_fill_manual(values = c("MoE" = "#2196F3", "Baseline" = "#FF9800"),
                    name = "Type") +
  coord_flip() +
  labs(title = "Break Detection F1 (Residual k=2.5, avg across commodities)",
       x = NULL, y = "Average F1") +
  theme_minimal(base_size = 12)
ggsave(file.path(OUTPUT_DIR, "fig_moe_variant_comparison.png"),
       p1, width = 10, height = 6, dpi = 150)

# 10.2 RMSE comparison
p2 <- ggplot(summary_res, aes(x = reorder(Variant, -Avg_RMSE), y = Avg_RMSE)) +
  geom_col(aes(fill = ifelse(Variant %in% baseline_names, "Baseline", "MoE")),
           width = 0.7) +
  scale_fill_manual(values = c("MoE" = "#2196F3", "Baseline" = "#FF9800"),
                    name = "Type") +
  coord_flip() +
  labs(title = "Forecast Accuracy (RMSE, avg across commodities)",
       x = NULL, y = "Average RMSE") +
  theme_minimal(base_size = 12)
ggsave(file.path(OUTPUT_DIR, "fig_moe_rmse_comparison.png"),
       p2, width = 10, height = 6, dpi = 150)

# 10.3 Feature importance per expert
if (nrow(importance_all) > 0) {
  p3 <- ggplot(imp_summary, aes(x = reorder(Feature, Avg_Gain),
                                 y = Avg_Gain, fill = Expert)) +
    geom_col(position = "dodge", width = 0.7) +
    scale_fill_manual(values = c("Low-Vol" = "#4CAF50", "High-Vol" = "#F44336")) +
    coord_flip() +
    labs(title = paste("Feature Importance per Expert (", best_moe, ")"),
         x = NULL, y = "Average Gain") +
    theme_minimal(base_size = 12)
  ggsave(file.path(OUTPUT_DIR, "fig_moe_expert_importance.png"),
         p3, width = 10, height = 5, dpi = 150)
}

# 10.4 Per-commodity results
per_com <- all_results %>%
  filter(Detection == "Residual-k2.5") %>%
  select(Commodity, Variant, RMSE, F1)

p4 <- ggplot(per_com, aes(x = Variant, y = F1, fill = Commodity)) +
  geom_col(position = "dodge", width = 0.7) +
  scale_fill_brewer(palette = "Set2") +
  theme_minimal(base_size = 11) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  labs(title = "F1 by Commodity and Variant (Residual k=2.5)",
       x = NULL, y = "F1")
ggsave(file.path(OUTPUT_DIR, "fig_moe_per_commodity.png"),
       p4, width = 12, height = 6, dpi = 150)

# 10.5 Robustness: windows
if (nrow(rob_win_summary) > 0) {
  p5 <- ggplot(rob_win_summary,
               aes(x = factor(Window), y = Avg_RMSE, color = Variant, group = Variant)) +
    geom_line(linewidth = 1) + geom_point(size = 3) +
    labs(title = "Training Window Sensitivity",
         x = "Training Window (days)", y = "Average RMSE") +
    theme_minimal(base_size = 12)
  ggsave(file.path(OUTPUT_DIR, "fig_moe_robustness_windows.png"),
         p5, width = 8, height = 5, dpi = 150)
}

# 10.6 Gating heatmap (Mode x Gate → F1)
heatmap_data <- summary_res %>%
  filter(!Variant %in% baseline_names) %>%
  mutate(Mode = sub("MoE-(.+)-(.+)", "\\1", Variant),
         Gate = sub("MoE-(.+)-(.+)", "\\2", Variant))

if (nrow(heatmap_data) > 0) {
  p6 <- ggplot(heatmap_data, aes(x = Gate, y = Mode, fill = Avg_F1)) +
    geom_tile(color = "white", linewidth = 1) +
    geom_text(aes(label = Avg_F1), size = 5, fontface = "bold") +
    scale_fill_gradient(low = "#FFCDD2", high = "#4CAF50") +
    labs(title = "MoE F1 Heatmap (Residual k=2.5)",
         x = "Gate Source", y = "Gating Mode") +
    theme_minimal(base_size = 13)
  ggsave(file.path(OUTPUT_DIR, "fig_moe_gating_heatmap.png"),
         p6, width = 7, height = 4, dpi = 150)
}

cat("\n================================================================\n")
cat("MoE ANALYSIS COMPLETE\n")
cat("Output files saved to:", OUTPUT_DIR, "\n")
cat("================================================================\n")
