########################################################################
# ecm_precrisis_v2.R — Re-estimate ECM with PRE-CRISIS sample (2000-2021)
#
# Purpose: Validate Section 4.8 case study claim by checking whether
# ECM parameters change materially when 2022-2024 (Russia-Ukraine crisis)
# is excluded from the estimation window.
#
# Pipeline (mirrors ecm_model_monthly.R):
#   1. Load CBOT monthly + FAOSTAT annual
#   2. Chow-Lin disaggregation annual → monthly (using full data)
#   3. Filter monthly series to Year <= 2021
#   4. Johansen + ECM on filtered subsample
#   5. Bootstrap CIs (500 reps for speed)
#   6. Compare with full-sample reference (paper Table 7)
#
# Output: output/table_ecm_precrisis_comparison.csv
########################################################################

suppressPackageStartupMessages({
  library(dplyr)
  library(urca)
  library(vars)
  library(tempdisagg)
  library(zoo)
  library(data.table)
})

cat("================================================================\n")
cat("ECM PRE-CRISIS RE-ESTIMATION (2000-2021)\n")
cat("================================================================\n\n")

PRECRISIS_END_YEAR <- 2021

BASE <- normalizePath(file.path(getwd()), winslash = "/")
DATA_DIR <- file.path(BASE, "data")
OUTPUT_DIR <- file.path(BASE, "output")

# --- Load CBOT monthly ---
cbot_monthly <- read.csv(file.path(DATA_DIR, "cbot_monthly.csv"), stringsAsFactors = FALSE)
cbot_monthly$Date <- as.Date(cbot_monthly$Date)
cat(sprintf("CBOT monthly: %d obs (range %s - %s)\n",
            nrow(cbot_monthly), min(cbot_monthly$Date), max(cbot_monthly$Date)))

# --- Load FAOSTAT producer prices ---
faostat_file <- file.path(DATA_DIR, "faostat_producer_prices.csv")
if (!file.exists(faostat_file)) {
  faostat_file <- file.path(DATA_DIR, "faostat_producer_prices.csv.gz")
}
pp_raw <- fread(faostat_file, showProgress = FALSE)
pp_usd <- pp_raw[element_code == 5532]

target_countries <- c("Brazil", "India", "Nigeria", "Mexico", "Egypt",
                      "Argentina", "Pakistan", "Ethiopia", "Morocco",
                      "Paraguay", "Indonesia", "South Africa")
pp_usd <- pp_usd[area %in% target_countries]

item_map <- c("Maize (corn)" = "Corn",
              "Oats" = "Oats",
              "Wheat" = "KC_HRW_Wheat",
              "Rice, paddy (rice milled equivalent)" = "Rough_Rice",
              "Meat of cattle with the bone, fresh or chilled" = "Feeder_Cattle",
              "Soya beans" = "Soybeans")
pp_usd <- pp_usd[item %in% names(item_map)]
pp_usd$Commodity <- item_map[pp_usd$item]

pp_local <- data.frame(
  Country = pp_usd$area,
  Commodity = pp_usd$Commodity,
  Year = as.integer(pp_usd$year),
  Local_Price = as.numeric(pp_usd$value),
  stringsAsFactors = FALSE
)
pp_local <- pp_local[!is.na(pp_local$Local_Price) & pp_local$Local_Price > 0, ]
cat(sprintf("FAOSTAT annual: %d obs (range %d - %d)\n\n",
            nrow(pp_local), min(pp_local$Year), max(pp_local$Year)))

# --- Chow-Lin disaggregation per pair ---
cat("--- Chow-Lin disaggregation ---\n")

MIN_ANNUAL_OBS <- 15
pairs <- pp_local %>%
  group_by(Country, Commodity) %>%
  summarise(N = n(), Year_Min = min(Year), Year_Max = max(Year), .groups = "drop") %>%
  filter(N >= MIN_ANNUAL_OBS)

cat(sprintf("Pairs with >= %d annual obs: %d\n", MIN_ANNUAL_OBS, nrow(pairs)))

monthly_local <- data.frame()

for (i in 1:nrow(pairs)) {
  cty <- pairs$Country[i]
  com <- pairs$Commodity[i]

  sub_annual <- pp_local %>% filter(Country == cty, Commodity == com) %>% arrange(Year)
  yr_range <- range(sub_annual$Year)
  sub_cbot <- cbot_monthly %>%
    filter(Commodity == com, Year >= yr_range[1], Year <= yr_range[2]) %>%
    arrange(Date)

  all_years <- seq(yr_range[1], yr_range[2])
  sub_annual_full <- data.frame(Year = all_years)
  sub_annual_full <- merge(sub_annual_full, sub_annual[, c("Year", "Local_Price")],
                           by = "Year", all.x = TRUE)
  sub_annual_full$Local_Price <- approx(
    sub_annual_full$Year, sub_annual_full$Local_Price,
    xout = sub_annual_full$Year, rule = 2)$y

  annual_ts <- ts(sub_annual_full$Local_Price, start = yr_range[1], frequency = 1)

  cbot_ind <- sub_cbot$CBOT_Price
  n_months_expected <- length(all_years) * 12
  if (length(cbot_ind) < n_months_expected) {
    cbot_ind <- c(cbot_ind, rep(tail(cbot_ind, 1), n_months_expected - length(cbot_ind)))
  } else if (length(cbot_ind) > n_months_expected) {
    cbot_ind <- cbot_ind[1:n_months_expected]
  }
  monthly_ind_ts <- ts(cbot_ind, start = c(yr_range[1], 1), frequency = 12)

  disagg <- tryCatch(
    td(annual_ts ~ monthly_ind_ts, to = "monthly", method = "chow-lin-maxlog"),
    error = function(e) tryCatch(
      td(annual_ts ~ monthly_ind_ts, to = "monthly", method = "chow-lin-minrss-ecotrim"),
      error = function(e2) tryCatch(
        td(annual_ts ~ 1, to = "monthly", method = "denton-cholette"),
        error = function(e3) NULL)))

  if (is.null(disagg)) next

  monthly_values <- as.numeric(predict(disagg))
  start_date <- as.Date(paste0(yr_range[1], "-01-01"))
  dates <- seq(start_date, by = "month", length.out = length(monthly_values))

  cbot_for_merge <- sub_cbot
  cbot_for_merge$MergeDate <- as.Date(paste(cbot_for_merge$Year, cbot_for_merge$Month, "01", sep = "-"))

  monthly_df <- data.frame(
    Country = cty, Commodity = com,
    Date = dates,
    Year = as.integer(format(dates, "%Y")),
    Month = as.integer(format(dates, "%m")),
    Local_Price_Monthly = monthly_values,
    stringsAsFactors = FALSE
  )
  monthly_df$MergeDate <- as.Date(paste(monthly_df$Year, monthly_df$Month, "01", sep = "-"))
  monthly_df <- merge(monthly_df, cbot_for_merge[, c("MergeDate", "CBOT_Price")],
                     by = "MergeDate", all.x = TRUE)
  monthly_df <- monthly_df[!is.na(monthly_df$CBOT_Price) & monthly_df$Local_Price_Monthly > 0, ]

  monthly_local <- rbind(monthly_local, monthly_df)
}

cat(sprintf("Total monthly observations (full sample): %d\n", nrow(monthly_local)))

# --- FILTER PRE-CRISIS (Year <= 2021) ---
monthly_precrisis <- monthly_local %>% filter(Year <= PRECRISIS_END_YEAR)
cat(sprintf("Pre-crisis subsample (Year <= %d): %d obs\n\n", PRECRISIS_END_YEAR, nrow(monthly_precrisis)))

# --- Estimate ECM on pre-crisis sample ---
cat("================================================================\n")
cat("PRE-CRISIS COINTEGRATION + ECM\n")
cat("================================================================\n\n")

MIN_MONTHLY_OBS <- 60

pairs_precrisis <- monthly_precrisis %>%
  group_by(Country, Commodity) %>%
  summarise(N = n(), .groups = "drop") %>%
  filter(N >= MIN_MONTHLY_OBS)

ecm_precrisis <- data.frame()

for (i in 1:nrow(pairs_precrisis)) {
  cty <- pairs_precrisis$Country[i]
  com <- pairs_precrisis$Commodity[i]

  sub <- monthly_precrisis %>% filter(Country == cty, Commodity == com) %>% arrange(Date)
  log_local <- log(sub$Local_Price_Monthly)
  log_cbot <- log(sub$CBOT_Price)
  n_obs <- length(log_local)

  K_var <- tryCatch({
    y_mat <- cbind(log_local, log_cbot)
    sel <- VARselect(y_mat, lag.max = min(12, floor(n_obs/5)), type = "const")
    max(2, sel$selection["AIC(n)"])
  }, error = function(e) 2)

  jres <- tryCatch({
    y_mat <- cbind(log_local, log_cbot)
    jo <- ca.jo(y_mat, type = "trace", ecdet = "const", K = K_var)
    trace_r0 <- jo@teststat[2]
    cval_r0 <- jo@cval[2, 2]
    cointegrated <- trace_r0 > cval_r0
    beta_lr <- -jo@V[2, 1] / jo@V[1, 1]
    list(cointegrated = cointegrated, trace_stat = trace_r0,
         cval = cval_r0, beta = beta_lr, jo = jo, K = K_var)
  }, error = function(e) list(cointegrated = FALSE, beta = NA, jo = NULL))

  if (jres$cointegrated && !is.null(jres$jo)) {
    fit <- tryCatch({
      vecm <- cajorls(jres$jo, r = 1)
      alpha_speed <- vecm$rlm$coefficients["ect1", 1]
      hl <- if (alpha_speed >= 0) NA
            else if (alpha_speed > -1) log(0.5) / log(1 + alpha_speed)
            else NA

      # Block bootstrap (preserves serial dependence; required for time series)
      # Block length L = round(N^(1/3)) per Hall-Horowitz-Jing rule
      n_boot <- 500
      L <- max(2, round(n_obs^(1/3)))
      n_blocks <- ceiling(n_obs / L)
      boot_alphas <- numeric(n_boot)
      boot_betas <- numeric(n_boot)
      y_mat <- cbind(log_local, log_cbot)

      for (b in 1:n_boot) {
        # Sample n_blocks block-starts uniformly with replacement,
        # concatenate blocks of length L, truncate to n_obs.
        block_starts <- sample(1:(n_obs - L + 1), n_blocks, replace = TRUE)
        idx <- as.vector(sapply(block_starts, function(s) s:(s + L - 1)))
        idx <- idx[1:n_obs]
        y_b <- y_mat[idx, ]
        bres <- tryCatch({
          jo_b <- ca.jo(y_b, type = "trace", ecdet = "const", K = K_var)
          v_b <- cajorls(jo_b, r = 1)
          c(v_b$rlm$coefficients["ect1", 1], -jo_b@V[2, 1] / jo_b@V[1, 1])
        }, error = function(e) c(NA, NA))
        boot_alphas[b] <- bres[1]
        boot_betas[b]  <- bres[2]
      }

      list(alpha = alpha_speed, beta = jres$beta, hl = hl,
           alpha_ci = quantile(boot_alphas, c(0.025, 0.975), na.rm = TRUE),
           beta_ci = quantile(boot_betas, c(0.025, 0.975), na.rm = TRUE))
    }, error = function(e) list(alpha = NA, beta = NA, hl = NA,
                                alpha_ci = c(NA, NA), beta_ci = c(NA, NA)))

    ecm_precrisis <- rbind(ecm_precrisis, data.frame(
      Country = cty, Commodity = com, N_Obs = n_obs,
      Alpha_Pre = round(fit$alpha, 4),
      Alpha_CI_Lo = round(fit$alpha_ci[1], 4),
      Alpha_CI_Hi = round(fit$alpha_ci[2], 4),
      Beta_Pre = round(fit$beta, 3),
      Beta_CI_Lo = round(fit$beta_ci[1], 3),
      Beta_CI_Hi = round(fit$beta_ci[2], 3),
      HL_Pre = round(fit$hl, 1),
      stringsAsFactors = FALSE))

    cat(sprintf("  %s - %s (n=%d): beta=%.3f [%.3f,%.3f], alpha=%.4f, HL=%.1f mo.\n",
                cty, com, n_obs, fit$beta, fit$beta_ci[1], fit$beta_ci[2],
                fit$alpha, ifelse(is.na(fit$hl), Inf, fit$hl)))
  }
}

cat(sprintf("\nPre-crisis ECM: %d cointegrated pairs estimated\n\n", nrow(ecm_precrisis)))

# --- Compare with full-sample (paper Table 7) ---
full_sample <- data.frame(
  Country = c("Paraguay","Paraguay","South Africa","South Africa","Paraguay","Brazil",
              "Nigeria","Egypt","Mexico","Pakistan","South Africa","Egypt"),
  Commodity = c("Soybeans","Corn","Corn","Soybeans","KC_HRW_Wheat","Soybeans",
                "Corn","KC_HRW_Wheat","Oats","KC_HRW_Wheat","Oats","Corn"),
  Alpha_Full = c(-0.055,-0.044,-0.037,-0.028,-0.027,-0.026,
                 -0.023,-0.015,-0.013,-0.010,-0.009,-0.007),
  Beta_Full = c(1.113,0.809,0.548,0.710,0.853,1.045,
                -0.100,0.780,0.452,0.722,0.899,0.976),
  HL_Full = c(12,15,18,25,25,26,30,47,55,73,77,95),
  stringsAsFactors = FALSE
)

comparison <- merge(full_sample, ecm_precrisis, by = c("Country", "Commodity"), all.x = TRUE)
comparison$Beta_Diff <- round(comparison$Beta_Pre - comparison$Beta_Full, 3)
comparison$Alpha_Diff <- round(comparison$Alpha_Pre - comparison$Alpha_Full, 4)
comparison$HL_Diff <- round(comparison$HL_Pre - comparison$HL_Full, 1)
comparison$Beta_In_CI <- with(comparison,
  !is.na(Beta_CI_Lo) & Beta_Full >= Beta_CI_Lo & Beta_Full <= Beta_CI_Hi)

cat("================================================================\n")
cat("COMPARISON: PRE-CRISIS vs FULL SAMPLE\n")
cat("================================================================\n\n")
print(comparison[, c("Country", "Commodity", "Beta_Full", "Beta_Pre",
                     "Beta_CI_Lo", "Beta_CI_Hi", "Beta_In_CI",
                     "HL_Full", "HL_Pre")])

# --- Save comparison ---
out_file <- file.path(OUTPUT_DIR, "table_ecm_precrisis_comparison.csv")
write.csv(comparison, out_file, row.names = FALSE)
cat(sprintf("\nSaved: %s\n", out_file))

# --- Summary stats ---
beta_in_ci <- sum(comparison$Beta_In_CI, na.rm = TRUE)
n_pairs <- sum(!is.na(comparison$Beta_Pre))
cat(sprintf("\nFull-sample beta within pre-crisis 95%% CI: %d / %d pairs\n",
            beta_in_ci, n_pairs))

cat("\nDone.\n")
