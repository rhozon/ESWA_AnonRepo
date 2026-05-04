########################################################################
# ecm_model_monthly.R — ECM with Monthly Data via Chow-Lin Disaggregation
#
# Improvement over ecm_model.R:
#   - Converts annual FAOSTAT to monthly via Chow-Lin (tempdisagg)
#   - Uses CBOT monthly as high-frequency indicator
#   - N=200-300 monthly obs instead of N=21-25 annual
#   - Bootstrap confidence intervals for ECM parameters
#
# Required packages: urca, vars, tseries, tempdisagg, quantmod, zoo
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

suppressPackageStartupMessages({
  library(urca)
  library(vars)
  library(tseries)
  library(tempdisagg)
  library(quantmod)
  library(zoo)
})

cat("================================================================\n")
cat("ECM — MONTHLY DATA VIA CHOW-LIN DISAGGREGATION\n")
cat("================================================================\n\n")

# =====================================================================
# 1. LOAD AND AGGREGATE CBOT DATA TO MONTHLY
# =====================================================================
cat("--- Loading CBOT data and aggregating to monthly ---\n")

cbot_tickers <- c(Corn = "ZC=F", Oats = "ZO=F", KC_HRW_Wheat = "KE=F",
                  Rough_Rice = "ZR=F", Feeder_Cattle = "GF=F",
                  Soybeans = "ZS=F", Soybean_Meal = "ZM=F", Soybean_Oil = "ZL=F")
cbot_monthly_file <- file.path(DATA_DIR, "cbot_monthly.csv")

if (file.exists(cbot_monthly_file)) {
  cat("Using cached CBOT monthly data.\n")
  cbot_monthly <- read.csv(cbot_monthly_file, stringsAsFactors = FALSE)
} else {
  cat("Downloading extended CBOT futures data from Yahoo Finance...\n")
  cbot_monthly <- data.frame()

  for (com_name in names(cbot_tickers)) {
    ticker <- cbot_tickers[com_name]
    cat(sprintf("  %s (%s)...\n", com_name, ticker))

    xts_data <- tryCatch({
      getSymbols(ticker, src = "yahoo", from = "1990-01-01",
                 auto.assign = FALSE, warnings = FALSE)
    }, error = function(e) {
      cat("    Download failed:", e$message, "\n")
      NULL
    })

    if (!is.null(xts_data) && nrow(xts_data) > 0) {
      close_col <- if (ncol(xts_data) >= 6) 6 else 4
      prices <- data.frame(
        Date = index(xts_data),
        Price = as.numeric(xts_data[, close_col]),
        stringsAsFactors = FALSE
      )
      prices <- prices[!is.na(prices$Price) & prices$Price > 0, ]
      prices$YearMonth <- format(prices$Date, "%Y-%m")
      prices$Year <- as.integer(format(prices$Date, "%Y"))
      prices$Month <- as.integer(format(prices$Date, "%m"))

      monthly <- prices %>%
        group_by(Year, Month) %>%
        summarise(CBOT_Price = mean(Price, na.rm = TRUE), .groups = "drop") %>%
        mutate(Commodity = com_name,
               Date = as.Date(paste(Year, Month, "01", sep = "-")))

      cbot_monthly <- rbind(cbot_monthly, as.data.frame(monthly))
      cat(sprintf("    Got %d months: %s to %s\n",
                  nrow(monthly),
                  min(monthly$Date), max(monthly$Date)))
    }
  }

  if (nrow(cbot_monthly) > 0) {
    write.csv(cbot_monthly, cbot_monthly_file, row.names = FALSE)
  }
}

cat(sprintf("CBOT monthly: %d observations\n", nrow(cbot_monthly)))

# Also compute CBOT annual for Chow-Lin
cbot_annual <- cbot_monthly %>%
  group_by(Year, Commodity) %>%
  summarise(CBOT_Annual = mean(CBOT_Price, na.rm = TRUE), .groups = "drop")

# =====================================================================
# 2. LOAD FAOSTAT PRODUCER PRICES (ANNUAL)
# =====================================================================
cat("\n--- Loading FAOSTAT producer prices ---\n")

faostat_file <- file.path(DATA_DIR, "faostat_producer_prices.csv")
if (!file.exists(faostat_file)) {
  stop("FAOSTAT data file not found: ", faostat_file)
}

pp_raw <- data.table::fread(faostat_file, showProgress = FALSE)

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
# Note: Soybean_Meal and Soybean_Oil are NOT available in FAOSTAT producer prices.
# ECM covers 6/8 commodities.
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

cat(sprintf("FAOSTAT annual: %d observations\n", nrow(pp_local)))

# =====================================================================
# 3. CHOW-LIN TEMPORAL DISAGGREGATION: ANNUAL → MONTHLY
# =====================================================================
cat("\n================================================================\n")
cat("CHOW-LIN TEMPORAL DISAGGREGATION\n")
cat("================================================================\n\n")

MIN_ANNUAL_OBS <- 15
monthly_local <- data.frame()

pairs <- pp_local %>%
  group_by(Country, Commodity) %>%
  summarise(N = n(), Year_Min = min(Year), Year_Max = max(Year), .groups = "drop") %>%
  filter(N >= MIN_ANNUAL_OBS)

cat(sprintf("Pairs with >= %d annual obs: %d\n", MIN_ANNUAL_OBS, nrow(pairs)))

for (i in 1:nrow(pairs)) {
  cty <- pairs$Country[i]
  com <- pairs$Commodity[i]
  n_ann <- pairs$N[i]

  # Get annual local prices for this pair
  sub_annual <- pp_local %>%
    filter(Country == cty, Commodity == com) %>%
    arrange(Year)

  # Get monthly CBOT indicator for matching years
  yr_range <- range(sub_annual$Year)
  sub_cbot_monthly <- cbot_monthly %>%
    filter(Commodity == com, Year >= yr_range[1], Year <= yr_range[2]) %>%
    arrange(Date)

  # Need continuous annual series for tempdisagg
  all_years <- seq(yr_range[1], yr_range[2])
  sub_annual_full <- data.frame(Year = all_years)
  sub_annual_full <- merge(sub_annual_full, sub_annual[, c("Year", "Local_Price")],
                           by = "Year", all.x = TRUE)

  # Interpolate missing annual values (linear)
  sub_annual_full$Local_Price <- approx(
    sub_annual_full$Year, sub_annual_full$Local_Price,
    xout = sub_annual_full$Year, rule = 2)$y

  # Create ts objects
  annual_ts <- ts(sub_annual_full$Local_Price, start = yr_range[1], frequency = 1)

  # Create monthly indicator ts
  cbot_monthly_indicator <- sub_cbot_monthly$CBOT_Price
  n_months_expected <- length(all_years) * 12

  # Pad or trim CBOT monthly to match exactly
  if (length(cbot_monthly_indicator) < n_months_expected) {
    # Pad with last known value
    cbot_monthly_indicator <- c(cbot_monthly_indicator,
      rep(tail(cbot_monthly_indicator, 1),
          n_months_expected - length(cbot_monthly_indicator)))
  } else if (length(cbot_monthly_indicator) > n_months_expected) {
    cbot_monthly_indicator <- cbot_monthly_indicator[1:n_months_expected]
  }

  monthly_indicator_ts <- ts(cbot_monthly_indicator,
                              start = c(yr_range[1], 1), frequency = 12)

  # Chow-Lin disaggregation
  disagg <- tryCatch({
    td(annual_ts ~ monthly_indicator_ts,
       to = "monthly", method = "chow-lin-maxlog")
  }, error = function(e) {
    tryCatch({
      td(annual_ts ~ monthly_indicator_ts,
         to = "monthly", method = "chow-lin-minrss-ecotrim")
    }, error = function(e2) {
      tryCatch({
        td(annual_ts ~ 1, to = "monthly", method = "denton-cholette")
      }, error = function(e3) NULL)
    })
  })

  if (is.null(disagg)) {
    cat(sprintf("  SKIP %s - %s: Chow-Lin failed\n", cty, com))
    next
  }

  monthly_values <- as.numeric(predict(disagg))
  n_months <- length(monthly_values)

  # Create date sequence
  start_date <- as.Date(paste0(yr_range[1], "-01-01"))
  dates <- seq(start_date, by = "month", length.out = n_months)

  # Get CBOT monthly for same dates
  cbot_for_merge <- sub_cbot_monthly
  cbot_for_merge$MergeDate <- as.Date(paste(cbot_for_merge$Year,
                                             cbot_for_merge$Month, "01", sep = "-"))

  monthly_df <- data.frame(
    Country = cty, Commodity = com,
    Date = dates,
    Year = as.integer(format(dates, "%Y")),
    Month = as.integer(format(dates, "%m")),
    Local_Price_Monthly = monthly_values,
    stringsAsFactors = FALSE
  )

  # Merge with CBOT monthly
  monthly_df$MergeDate <- as.Date(paste(monthly_df$Year, monthly_df$Month, "01", sep = "-"))
  monthly_df <- merge(monthly_df,
                       cbot_for_merge[, c("MergeDate", "CBOT_Price")],
                       by = "MergeDate", all.x = TRUE)

  # Remove rows without CBOT data
  monthly_df <- monthly_df[!is.na(monthly_df$CBOT_Price) &
                            monthly_df$Local_Price_Monthly > 0, ]

  monthly_local <- rbind(monthly_local, monthly_df)

  cat(sprintf("  %s - %s: %d annual -> %d monthly observations\n",
              cty, com, n_ann, nrow(monthly_df)))
}

cat(sprintf("\nTotal monthly observations: %d\n", nrow(monthly_local)))

# =====================================================================
# 4. COINTEGRATION AND ECM ON MONTHLY DATA
# =====================================================================
cat("\n================================================================\n")
cat("COINTEGRATION ANALYSIS (Monthly Data)\n")
cat("================================================================\n\n")

MIN_MONTHLY_OBS <- 60  # at least 5 years of monthly data

coint_results <- data.frame()
ecm_params <- data.frame()

pairs_monthly <- monthly_local %>%
  group_by(Country, Commodity) %>%
  summarise(N = n(), .groups = "drop") %>%
  filter(N >= MIN_MONTHLY_OBS)

cat(sprintf("Pairs with >= %d monthly obs: %d\n\n", MIN_MONTHLY_OBS, nrow(pairs_monthly)))

for (i in 1:nrow(pairs_monthly)) {
  cty <- pairs_monthly$Country[i]
  com <- pairs_monthly$Commodity[i]

  sub <- monthly_local %>%
    filter(Country == cty, Commodity == com) %>%
    arrange(Date)

  log_local <- log(sub$Local_Price_Monthly)
  log_cbot <- log(sub$CBOT_Price)
  n_obs <- length(log_local)

  # ADF tests for unit roots
  max_lags <- max(1, min(12, floor(12 * (n_obs / 100)^(1/4))))

  adf_local <- tryCatch({
    ur.df(log_local, type = "drift", lags = min(max_lags, floor(n_obs/4)),
          selectlags = "AIC")
  }, error = function(e) NULL)

  adf_cbot <- tryCatch({
    ur.df(log_cbot, type = "drift", lags = min(max_lags, floor(n_obs/4)),
          selectlags = "AIC")
  }, error = function(e) NULL)

  local_i1 <- !is.null(adf_local) && adf_local@teststat[1] > adf_local@cval[1, 2]
  cbot_i1 <- !is.null(adf_cbot) && adf_cbot@teststat[1] > adf_cbot@cval[1, 2]

  # Johansen cointegration test
  # K = number of lags in VAR (use AIC, max 12 for monthly)
  K_var <- tryCatch({
    y_mat <- cbind(log_local, log_cbot)
    sel <- VARselect(y_mat, lag.max = min(12, floor(n_obs/5)), type = "const")
    max(2, sel$selection["AIC(n)"])
  }, error = function(e) 2)

  johansen_result <- tryCatch({
    y_mat <- cbind(log_local, log_cbot)
    jo <- ca.jo(y_mat, type = "trace", ecdet = "const", K = K_var)
    trace_r0 <- jo@teststat[2]
    cval_r0 <- jo@cval[2, 2]
    cointegrated <- trace_r0 > cval_r0
    beta_lr <- jo@V[2, 1] / jo@V[1, 1]

    list(cointegrated = cointegrated, trace_stat = trace_r0,
         cval = cval_r0, beta = -beta_lr, jo = jo, K = K_var)
  }, error = function(e) {
    list(cointegrated = FALSE, trace_stat = NA, cval = NA,
         beta = NA, jo = NULL, K = K_var)
  })

  yr_range <- paste0(min(sub$Year), "-", max(sub$Year))

  coint_results <- rbind(coint_results, data.frame(
    Country = cty, Commodity = com, N_Obs = n_obs,
    Year_Range = yr_range,
    Frequency = "Monthly",
    Local_I1 = local_i1, CBOT_I1 = cbot_i1,
    VAR_Lags = K_var,
    Johansen_Trace = round(johansen_result$trace_stat, 2),
    Johansen_CV5 = round(johansen_result$cval, 2),
    Cointegrated = johansen_result$cointegrated,
    Beta_LR = round(johansen_result$beta, 3),
    stringsAsFactors = FALSE))

  # Estimate ECM if cointegrated
  if (johansen_result$cointegrated && !is.null(johansen_result$jo)) {
    ecm_fit <- tryCatch({
      vecm <- cajorls(johansen_result$jo, r = 1)

      alpha_speed <- vecm$rlm$coefficients["ect1", 1]

      coef_names <- rownames(vecm$rlm$coefficients)
      gamma_idx <- grep("log_cbot.dl", coef_names)
      gamma_sr <- if (length(gamma_idx) > 0) {
        vecm$rlm$coefficients[gamma_idx[1], 1]
      } else NA

      # Half-life in MONTHS (monthly data now)
      half_life <- if (alpha_speed >= 0) {
        NA
      } else if (alpha_speed > -1) {
        log(0.5) / log(1 + alpha_speed)
      } else if (alpha_speed > -2) {
        log(0.5) / log(abs(1 + alpha_speed))
      } else {
        NA
      }

      # R-squared
      s <- summary(vecm$rlm)
      r2 <- tryCatch({
        if (is.list(s) && !is.null(s$`Response log_local`)) {
          s$`Response log_local`$r.squared
        } else if (is.list(s) && length(s) > 0) {
          s[[1]]$r.squared
        } else {
          s$r.squared[1]
        }
      }, error = function(e) NA)

      # Standard errors via bootstrap (1000 replications)
      boot_alphas <- c()
      boot_betas <- c()
      n_boot <- 1000
      y_mat <- cbind(log_local, log_cbot)

      for (b in 1:n_boot) {
        idx <- sample(1:n_obs, n_obs, replace = TRUE)
        idx <- sort(idx)  # preserve temporal ordering
        y_boot <- y_mat[idx, ]

        boot_result <- tryCatch({
          jo_b <- ca.jo(y_boot, type = "trace", ecdet = "const", K = K_var)
          vecm_b <- cajorls(jo_b, r = 1)
          alpha_b <- vecm_b$rlm$coefficients["ect1", 1]
          beta_b <- -jo_b@V[2, 1] / jo_b@V[1, 1]
          c(alpha_b, beta_b)
        }, error = function(e) c(NA, NA))

        boot_alphas <- c(boot_alphas, boot_result[1])
        boot_betas <- c(boot_betas, boot_result[2])
      }

      alpha_se <- sd(boot_alphas, na.rm = TRUE)
      beta_se <- sd(boot_betas, na.rm = TRUE)
      alpha_ci_lo <- quantile(boot_alphas, 0.025, na.rm = TRUE)
      alpha_ci_hi <- quantile(boot_alphas, 0.975, na.rm = TRUE)
      beta_ci_lo <- quantile(boot_betas, 0.025, na.rm = TRUE)
      beta_ci_hi <- quantile(boot_betas, 0.975, na.rm = TRUE)

      list(alpha = alpha_speed, gamma = gamma_sr, half_life = half_life,
           r2 = r2, alpha_se = alpha_se, beta_se = beta_se,
           alpha_ci = c(alpha_ci_lo, alpha_ci_hi),
           beta_ci = c(beta_ci_lo, beta_ci_hi))
    }, error = function(e) {
      cat(sprintf("    ECM estimation error: %s\n", e$message))
      list(alpha = NA, gamma = NA, half_life = NA, r2 = NA,
           alpha_se = NA, beta_se = NA,
           alpha_ci = c(NA, NA), beta_ci = c(NA, NA))
    })

    # Skip if alpha > 0 (no error correction)
    if (!is.na(ecm_fit$alpha) && ecm_fit$alpha > 0) {
      cat(sprintf("  %s - %s (n=%d): alpha > 0, NO error correction\n", cty, com, n_obs))
      next
    }

    ecm_params <- rbind(ecm_params, data.frame(
      Country = cty, Commodity = com,
      N_Obs = n_obs,
      Alpha_Speed = round(ecm_fit$alpha, 4),
      Alpha_SE = round(ecm_fit$alpha_se, 4),
      Alpha_CI_Lo = round(ecm_fit$alpha_ci[1], 4),
      Alpha_CI_Hi = round(ecm_fit$alpha_ci[2], 4),
      Beta_LongRun = round(johansen_result$beta, 3),
      Beta_SE = round(ecm_fit$beta_se, 3),
      Beta_CI_Lo = round(ecm_fit$beta_ci[1], 3),
      Beta_CI_Hi = round(ecm_fit$beta_ci[2], 3),
      Gamma_ShortRun = round(ecm_fit$gamma, 4),
      HalfLife_Months = round(ecm_fit$half_life, 1),
      R2 = round(ecm_fit$r2, 3),
      stringsAsFactors = FALSE))

    cat(sprintf("  %s - %s (n=%d): Coint=YES, beta=%.3f [%.3f,%.3f], alpha=%.4f [%.4f,%.4f], HL=%.1f mo.\n",
                cty, com, n_obs, johansen_result$beta,
                ecm_fit$beta_ci[1], ecm_fit$beta_ci[2],
                ecm_fit$alpha,
                ecm_fit$alpha_ci[1], ecm_fit$alpha_ci[2],
                ifelse(is.na(ecm_fit$half_life), Inf, ecm_fit$half_life)))
  } else {
    cat(sprintf("  %s - %s (n=%d): Coint=NO (trace=%.2f, cv=%.2f)\n",
                cty, com, n_obs,
                ifelse(is.na(johansen_result$trace_stat), 0, johansen_result$trace_stat),
                ifelse(is.na(johansen_result$cval), 0, johansen_result$cval)))
  }
}

# =====================================================================
# 5. SAVE RESULTS
# =====================================================================
cat("\n--- Saving results ---\n")

write.csv(coint_results, file.path(OUTPUT_DIR, "table_ecm_monthly_cointegration.csv"),
          row.names = FALSE)

if (nrow(ecm_params) > 0) {
  write.csv(ecm_params, file.path(OUTPUT_DIR, "table_ecm_monthly_parameters.csv"),
            row.names = FALSE)
}

# =====================================================================
# 6. PLOTS
# =====================================================================
cat("--- Generating plots ---\n")

# 6.1 ECM parameters with CIs
if (nrow(ecm_params) > 0) {
  ecm_plot <- ecm_params %>%
    mutate(Pair = paste(Country, Commodity, sep = "\n")) %>%
    arrange(HalfLife_Months)

  ecm_plot$Pair <- factor(ecm_plot$Pair, levels = ecm_plot$Pair)

  p1 <- ggplot(ecm_plot, aes(x = Pair, y = Beta_LongRun)) +
    geom_point(size = 3, color = "#2196F3") +
    geom_errorbar(aes(ymin = Beta_CI_Lo, ymax = Beta_CI_Hi),
                  width = 0.3, color = "#2196F3") +
    geom_hline(yintercept = 1, linetype = "dashed", color = "red", alpha = 0.5) +
    labs(title = "Long-run elasticity (beta) with 95% bootstrap CI",
         subtitle = "Monthly data via Chow-Lin disaggregation",
         x = NULL, y = expression(beta)) +
    theme_minimal(base_size = 12) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))

  p2 <- ggplot(ecm_plot, aes(x = Pair, y = Alpha_Speed)) +
    geom_point(size = 3, color = "#FF5722") +
    geom_errorbar(aes(ymin = Alpha_CI_Lo, ymax = Alpha_CI_Hi),
                  width = 0.3, color = "#FF5722") +
    geom_hline(yintercept = 0, linetype = "dashed", color = "gray50") +
    labs(title = "Speed of adjustment (alpha) with 95% bootstrap CI",
         subtitle = "Monthly data via Chow-Lin disaggregation",
         x = NULL, y = expression(alpha)) +
    theme_minimal(base_size = 12) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))

  # Combined plot
  suppressPackageStartupMessages(library(gridExtra))
  p_combined <- grid.arrange(p1, p2, ncol = 1)
  ggsave(file.path(OUTPUT_DIR, "fig_ecm_monthly_parameters.png"),
         p_combined, width = 12, height = 10, dpi = 300)

  # Half-life barplot
  p3 <- ggplot(ecm_plot, aes(x = Pair, y = HalfLife_Months, fill = Commodity)) +
    geom_col(width = 0.7) +
    geom_text(aes(label = paste0(HalfLife_Months, " mo.")), vjust = -0.5, size = 3) +
    scale_fill_brewer(palette = "Set2") +
    labs(title = "Half-life of price adjustment (months)",
         subtitle = "Monthly data via Chow-Lin disaggregation",
         x = NULL, y = "Half-life (months)") +
    theme_minimal(base_size = 12) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
  ggsave(file.path(OUTPUT_DIR, "fig_ecm_monthly_halflife.png"),
         p3, width = 12, height = 6, dpi = 150)
}

# =====================================================================
# 7. SUMMARY
# =====================================================================
cat("\n================================================================\n")
cat("ECM MONTHLY ANALYSIS COMPLETE\n")
cat("================================================================\n\n")

cat(sprintf("Total pairs tested: %d\n", nrow(coint_results)))
cat(sprintf("Cointegrated (5%%): %d\n", sum(coint_results$Cointegrated)))
if (nrow(ecm_params) > 0) {
  cat(sprintf("Valid ECM pairs (alpha < 0): %d\n", nrow(ecm_params)))
  cat(sprintf("Beta range: %.3f to %.3f\n",
              min(ecm_params$Beta_LongRun, na.rm = TRUE),
              max(ecm_params$Beta_LongRun, na.rm = TRUE)))
  cat(sprintf("Alpha range: %.4f to %.4f\n",
              min(ecm_params$Alpha_Speed, na.rm = TRUE),
              max(ecm_params$Alpha_Speed, na.rm = TRUE)))
  cat(sprintf("Half-life range: %.1f to %.1f months\n",
              min(ecm_params$HalfLife_Months, na.rm = TRUE),
              max(ecm_params$HalfLife_Months, na.rm = TRUE)))
}
cat("\nOutput files saved to:", OUTPUT_DIR, "\n")
cat("================================================================\n")
