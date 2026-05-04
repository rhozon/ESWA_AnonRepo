########################################################################
# utils.R — Shared utility functions for commodity regime project
#
# Functions:
#   evaluate_breaks()  — Match predicted/actual breaks within tolerance
#   fit_hmm_probs()    — Fit 2-state HMM, return P(high-vol)
#   fit_msar_probs()   — Fit 2-regime MS-AR, return P(high-vol)
#   fit_msgarch_vol()  — Fit MS-GARCH, return conditional volatility
#   build_lag_matrix() — Build lagged return matrix
#   load_and_prepare_data() — Load prices, compute returns & breaks
########################################################################

suppressPackageStartupMessages({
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
})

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

COMMS          <- c("Corn", "Oats", "KC_HRW_Wheat", "Rough_Rice",
                     "Feeder_Cattle", "Soybeans", "Soybean_Meal", "Soybean_Oil")
ROLLING_WINDOW <- 63
SPIKE_THRESH   <- 2.5
N_LAGS         <- 5

# =====================================================================
# BREAK EVALUATION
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
# RS MODEL HELPERS
# =====================================================================
fit_hmm_probs <- function(ret_vec) {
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
# LAG MATRIX
# =====================================================================
build_lag_matrix <- function(ret_vec, n_lags = N_LAGS) {
  n <- length(ret_vec)
  X <- matrix(NA, nrow = n, ncol = n_lags)
  for (l in 1:n_lags) X[, l] <- c(rep(NA, l), ret_vec[1:(n - l)])
  colnames(X) <- paste0("lag", 1:n_lags)
  X
}

# =====================================================================
# DATA LOADING + BREAK DEFINITION
# =====================================================================
load_and_prepare_data <- function() {
  raw <- fread(file.path(DATA_DIR, "commodity_prices.csv"))
  raw[, Date := as.Date(Date)]

  for (col in COMMS) {
    raw[[col]] <- na.locf(raw[[col]], na.rm = FALSE)
    raw[[col]] <- na.locf(raw[[col]], fromLast = TRUE, na.rm = FALSE)
    raw[[paste0("ret_", col)]] <- c(NA, diff(log(raw[[col]])))
  }
  dt <- raw[-1, ]

  for (col in COMMS) {
    ret <- dt[[paste0("ret_", col)]]
    rsd <- rollapply(ret, ROLLING_WINDOW, sd, fill = NA, align = "right")
    rmn <- rollapply(ret, ROLLING_WINDOW, mean, fill = NA, align = "right")
    spk <- abs(ret - rmn) > SPIKE_THRESH * rsd
    spk[is.na(spk)] <- FALSE
    break_event <- spk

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

  dt
}

# =====================================================================
# XGBOOST PARAMETER DEFAULTS
# =====================================================================
default_xgb_params <- function() {
  list(
    objective = "reg:squarederror",
    max_depth = 4, eta = 0.05,
    subsample = 0.8, colsample_bytree = 0.8, nthread = 1
  )
}

cat("utils.R loaded successfully.\n")
