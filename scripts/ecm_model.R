########################################################################
# ecm_model.R — Error Correction Model for Local Market Integration
#
# Connects CBOT international commodity prices with local market prices
# in developing countries via cointegration / ECM analysis.
#
# Pipeline:
#   1. Load FAOSTAT Producer Prices (annual, USD/tonne, element 5532)
#   2. Aggregate CBOT daily → annual averages
#   3. Test cointegration (ADF, Johansen)
#   4. Estimate ECM: ΔP_local = α(P_local - β·P_CBOT) + γ·ΔP_CBOT + ε
#   5. Simulate break impact: CBOT break → local price effect
#
# Required packages: urca, vars, tseries, zoo
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

suppressPackageStartupMessages({
  library(urca)
  library(vars)
  library(tseries)
})

cat("================================================================\n")
cat("ECM — LOCAL MARKET PRICE TRANSMISSION\n")
cat("================================================================\n\n")

# =====================================================================
# 1. LOAD AND AGGREGATE CBOT DATA TO ANNUAL
# =====================================================================
cat("--- Loading CBOT data (extended history for ECM) ---\n")

# Download extended CBOT futures history from Yahoo Finance (back to ~2000)
# to maximize overlap with FAOSTAT annual producer prices (1991-2024)
suppressPackageStartupMessages(library(quantmod))

cbot_tickers <- c(Corn = "ZC=F", Soybeans = "ZS=F", Wheat = "ZW=F")
cbot_extended_file <- file.path(DATA_DIR, "cbot_extended_annual.csv")

if (file.exists(cbot_extended_file)) {
  cat("Using cached extended CBOT data.\n")
  cbot_annual <- read.csv(cbot_extended_file, stringsAsFactors = FALSE)
} else {
  cat("Downloading extended CBOT futures data from Yahoo Finance...\n")
  cbot_annual <- data.frame()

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
      # Use adjusted close (column 6) or close (column 4)
      close_col <- if (ncol(xts_data) >= 6) 6 else 4
      prices <- data.frame(
        Date = index(xts_data),
        Price = as.numeric(xts_data[, close_col]),
        stringsAsFactors = FALSE
      )
      prices <- prices[!is.na(prices$Price) & prices$Price > 0, ]
      prices$Year <- as.integer(format(prices$Date, "%Y"))

      annual <- prices %>%
        group_by(Year) %>%
        summarise(CBOT_Price = mean(Price, na.rm = TRUE), .groups = "drop") %>%
        mutate(Commodity = com_name)

      cbot_annual <- rbind(cbot_annual, annual)
      cat(sprintf("    Got %d years: %d to %d\n",
                  nrow(annual), min(annual$Year), max(annual$Year)))
    }
  }

  # Cache for future runs
  if (nrow(cbot_annual) > 0) {
    write.csv(cbot_annual, cbot_extended_file, row.names = FALSE)
  }
}

# Fallback: if Yahoo download failed, use existing daily CBOT data
if (nrow(cbot_annual) == 0) {
  cat("Yahoo download failed. Falling back to project CBOT data.\n")
  dt <- load_and_prepare_data()
  dt$Year <- as.integer(format(dt$Date, "%Y"))

  for (col in COMMS) {
    annual <- dt %>%
      group_by(Year) %>%
      summarise(CBOT_Price = mean(.data[[col]], na.rm = TRUE), .groups = "drop") %>%
      mutate(Commodity = col)
    cbot_annual <- rbind(cbot_annual, annual)
  }
}

cat(sprintf("CBOT annual: %d observations, %d to %d\n",
            nrow(cbot_annual),
            min(cbot_annual$Year), max(cbot_annual$Year)))

# =====================================================================
# 2. LOAD FAOSTAT PRODUCER PRICES (REAL DATA)
# =====================================================================
cat("\n--- Loading FAOSTAT producer prices ---\n")

faostat_file <- file.path(DATA_DIR, "faostat_producer_prices.csv")

if (!file.exists(faostat_file)) {
  stop("FAOSTAT data file not found: ", faostat_file,
       "\nDownload from https://www.fao.org/faostat/en/#data/PP")
}

pp_raw <- data.table::fread(faostat_file, showProgress = FALSE)
cat(sprintf("FAOSTAT raw data: %d rows, %d columns\n", nrow(pp_raw), ncol(pp_raw)))
cat("  Columns: ", paste(names(pp_raw), collapse = ", "), "\n")

# --- Filter for USD/tonne producer prices (element_code = 5532) ---
pp_usd <- pp_raw[element_code == 5532]
cat(sprintf("  After USD filter (element_code=5532): %d rows\n", nrow(pp_usd)))

# --- Target countries ---
target_countries <- c("Brazil", "India", "Nigeria", "Mexico", "Egypt",
                      "Argentina", "Pakistan", "Ethiopia", "Morocco",
                      "Paraguay", "Indonesia", "South Africa")

pp_usd <- pp_usd[area %in% target_countries]
cat(sprintf("  After country filter: %d rows\n", nrow(pp_usd)))

# --- Map FAOSTAT item names to our commodity names ---
item_map <- c("Maize (corn)" = "Corn",
              "Oats" = "Oats",
              "Wheat" = "KC_HRW_Wheat",
              "Rice, paddy (rice milled equivalent)" = "Rough_Rice",
              "Meat of cattle with the bone, fresh or chilled" = "Feeder_Cattle",
              "Soya beans" = "Soybeans")

pp_usd <- pp_usd[item %in% names(item_map)]
pp_usd$Commodity <- item_map[pp_usd$item]
cat(sprintf("  After commodity filter: %d rows\n", nrow(pp_usd)))

# --- Clean and prepare ---
pp_local <- data.frame(
  Country    = pp_usd$area,
  Commodity  = pp_usd$Commodity,
  Year       = as.integer(pp_usd$year),
  Local_Price = as.numeric(pp_usd$value),
  stringsAsFactors = FALSE
)

# Remove invalid values
pp_local <- pp_local[!is.na(pp_local$Local_Price) & pp_local$Local_Price > 0, ]

# --- Merge with CBOT annual prices ---
pp_merged <- merge(pp_local, cbot_annual[, c("Year", "Commodity", "CBOT_Price")],
                   by = c("Year", "Commodity"), all.x = TRUE)
pp_merged <- pp_merged[!is.na(pp_merged$CBOT_Price), ]

# --- Summary of available pairs ---
pair_counts <- pp_merged %>%
  group_by(Country, Commodity) %>%
  summarise(N = n(), Year_Min = min(Year), Year_Max = max(Year), .groups = "drop") %>%
  arrange(desc(N))

cat(sprintf("\nAvailable country-commodity pairs: %d\n", nrow(pair_counts)))
cat("  Pairs with >= 15 years:\n")
good_pairs <- pair_counts[pair_counts$N >= 15, ]
for (i in 1:nrow(good_pairs)) {
  cat(sprintf("    %s × %s: %d years (%d-%d)\n",
              good_pairs$Country[i], good_pairs$Commodity[i],
              good_pairs$N[i], good_pairs$Year_Min[i], good_pairs$Year_Max[i]))
}

# Filter for pairs with at least 20 annual observations
MIN_OBS <- 20
pp_filtered <- pp_merged %>%
  group_by(Country, Commodity) %>%
  filter(n() >= MIN_OBS) %>%
  ungroup()

cat(sprintf("\nUsing %d country-commodity pairs with >= %d annual observations\n",
            nrow(unique(pp_filtered[, c("Country", "Commodity")])), MIN_OBS))

# =====================================================================
# 3. COINTEGRATION TESTING
# =====================================================================
cat("\n================================================================\n")
cat("COINTEGRATION ANALYSIS (Annual Data, FAOSTAT)\n")
cat("================================================================\n\n")

coint_results <- data.frame()
ecm_params    <- data.frame()

pairs <- unique(pp_filtered[, c("Country", "Commodity")])

for (i in 1:nrow(pairs)) {
  cty <- pairs$Country[i]
  com <- pairs$Commodity[i]

  sub <- pp_filtered %>%
    filter(Country == cty, Commodity == com) %>%
    arrange(Year)

  log_local <- log(sub$Local_Price)
  log_cbot  <- log(sub$CBOT_Price)
  n_obs <- length(log_local)

  # ---- ADF tests for unit roots ----
  # Max lags = floor(n^(1/3)) for annual data
  max_lags <- max(1, floor(n_obs^(1/3)))

  adf_local <- tryCatch({
    ur.df(log_local, type = "drift", lags = max_lags, selectlags = "AIC")
  }, error = function(e) NULL)

  adf_cbot <- tryCatch({
    ur.df(log_cbot, type = "drift", lags = max_lags, selectlags = "AIC")
  }, error = function(e) NULL)

  local_i1 <- !is.null(adf_local) && adf_local@teststat[1] > adf_local@cval[1, 2]
  cbot_i1  <- !is.null(adf_cbot) && adf_cbot@teststat[1] > adf_cbot@cval[1, 2]

  # ---- Johansen cointegration test ----
  johansen_result <- tryCatch({
    y_mat <- cbind(log_local, log_cbot)
    jo <- ca.jo(y_mat, type = "trace", ecdet = "const", K = 2)
    # r=0 rejected if test stat > critical value at 5%
    trace_r0 <- jo@teststat[2]
    cval_r0  <- jo@cval[2, 2]
    cointegrated <- trace_r0 > cval_r0

    # Extract long-run coefficient (beta)
    beta_lr <- jo@V[2, 1] / jo@V[1, 1]

    list(cointegrated = cointegrated, trace_stat = trace_r0,
         cval = cval_r0, beta = -beta_lr, jo = jo)
  }, error = function(e) {
    list(cointegrated = FALSE, trace_stat = NA, cval = NA, beta = NA, jo = NULL)
  })

  coint_results <- rbind(coint_results, data.frame(
    Country = cty, Commodity = com, N_Obs = n_obs,
    Year_Range = paste0(min(sub$Year), "-", max(sub$Year)),
    Local_I1 = local_i1, CBOT_I1 = cbot_i1,
    Johansen_Trace = round(johansen_result$trace_stat, 2),
    Johansen_CV5 = round(johansen_result$cval, 2),
    Cointegrated = johansen_result$cointegrated,
    Beta_LR = round(johansen_result$beta, 3),
    stringsAsFactors = FALSE))

  # ---- Estimate ECM if cointegrated ----
  if (johansen_result$cointegrated && !is.null(johansen_result$jo)) {
    ecm_fit <- tryCatch({
      vecm <- cajorls(johansen_result$jo, r = 1)

      # Extract ECM parameters
      alpha_speed <- vecm$rlm$coefficients["ect1", 1]

      # Short-run dynamics
      coef_names <- rownames(vecm$rlm$coefficients)
      gamma_idx <- grep("log_cbot.dl", coef_names)
      gamma_sr <- if (length(gamma_idx) > 0) {
        vecm$rlm$coefficients[gamma_idx[1], 1]
      } else NA

      # Half-life of adjustment (in years, since annual data)
      # For alpha < -1 (oscillatory convergence), use |1 + alpha|
      half_life <- if (alpha_speed >= 0) {
        NA  # No convergence
      } else if (alpha_speed > -1) {
        log(0.5) / log(1 + alpha_speed)  # Monotonic convergence
      } else if (alpha_speed > -2) {
        log(0.5) / log(abs(1 + alpha_speed))  # Oscillatory convergence
      } else {
        NA  # Explosive
      }

      # R-squared of ECM equation (first response = local price)
      s <- summary(vecm$rlm)
      r2 <- if (is.list(s) && !is.null(s$`Response log_local`)) {
        s$`Response log_local`$r.squared
      } else if (is.list(s) && length(s) > 0) {
        tryCatch(s[[1]]$r.squared, error = function(e) NA)
      } else {
        tryCatch(s$r.squared[1], error = function(e) NA)
      }

      list(alpha = alpha_speed, gamma = gamma_sr, half_life = half_life, r2 = r2)
    }, error = function(e) {
      list(alpha = NA, gamma = NA, half_life = NA, r2 = NA)
    })

    ecm_params <- rbind(ecm_params, data.frame(
      Country = cty, Commodity = com,
      N_Obs = n_obs,
      Alpha_Speed = round(ecm_fit$alpha, 4),
      Beta_LongRun = round(johansen_result$beta, 3),
      Gamma_ShortRun = round(ecm_fit$gamma, 4),
      HalfLife_Years = round(ecm_fit$half_life, 2),
      R2 = round(ecm_fit$r2, 3),
      stringsAsFactors = FALSE))

    cat(sprintf("  %s - %s (n=%d): Coint=YES, beta=%.3f, alpha=%.4f, gamma=%.3f, HL=%.1f years\n",
                cty, com, n_obs, johansen_result$beta, ecm_fit$alpha,
                ifelse(is.na(ecm_fit$gamma), 0, ecm_fit$gamma),
                ifelse(is.na(ecm_fit$half_life), Inf, ecm_fit$half_life)))
  } else {
    cat(sprintf("  %s - %s (n=%d): Coint=NO (trace=%.2f, cv=%.2f)\n",
                cty, com, n_obs,
                ifelse(is.na(johansen_result$trace_stat), 0, johansen_result$trace_stat),
                ifelse(is.na(johansen_result$cval), 0, johansen_result$cval)))
  }
}

# =====================================================================
# 4. BREAK IMPACT SIMULATION
# =====================================================================
cat("\n================================================================\n")
cat("BREAK IMPACT SIMULATION\n")
cat("================================================================\n\n")

# Simulate: a 10% CBOT price shock → local price impact over time
# Horizon is in years (annual data)
impact_results <- data.frame()
shock_pct <- 0.10

if (nrow(ecm_params) > 0) {
  for (i in 1:nrow(ecm_params)) {
    cty <- ecm_params$Country[i]
    com <- ecm_params$Commodity[i]
    alpha <- ecm_params$Alpha_Speed[i]
    beta  <- ecm_params$Beta_LongRun[i]
    gamma <- ecm_params$Gamma_ShortRun[i]

    if (is.na(alpha) || is.na(beta)) next

    # Simulate impulse response over 10 years
    horizon <- 10
    cum_effect <- numeric(horizon)
    cum_effect[1] <- ifelse(!is.na(gamma), gamma * shock_pct, 0)

    for (h in 2:horizon) {
      gap <- beta * shock_pct - cum_effect[h-1]
      cum_effect[h] <- cum_effect[h-1] + alpha * gap
    }

    lr_effect <- beta * shock_pct

    for (h in 1:horizon) {
      impact_results <- rbind(impact_results, data.frame(
        Country = cty, Commodity = com,
        Horizon_Years = h,
        Cumulative_Effect_Pct = round(cum_effect[h] * 100, 2),
        LongRun_Effect_Pct = round(lr_effect * 100, 2),
        stringsAsFactors = FALSE))
    }

    cat(sprintf("  %s - %s: 10%% CBOT shock -> %.1f%% local (1-yr), %.1f%% (long-run)\n",
                cty, com,
                cum_effect[1] * 100,
                lr_effect * 100))
  }
}

# =====================================================================
# 5. SAVE RESULTS
# =====================================================================
cat("\n--- Saving results ---\n")

write.csv(coint_results, file.path(OUTPUT_DIR, "table_ecm_cointegration.csv"),
          row.names = FALSE)

if (nrow(ecm_params) > 0) {
  write.csv(ecm_params, file.path(OUTPUT_DIR, "table_ecm_parameters.csv"),
            row.names = FALSE)
}

if (nrow(impact_results) > 0) {
  write.csv(impact_results, file.path(OUTPUT_DIR, "table_ecm_impact.csv"),
            row.names = FALSE)
}

# =====================================================================
# 6. PLOTS
# =====================================================================
cat("--- Generating plots ---\n")

# 6.1 Cointegration summary heatmap
if (nrow(coint_results) > 0) {
  p1 <- ggplot(coint_results, aes(x = Country, y = Commodity,
                                   fill = Cointegrated)) +
    geom_tile(color = "white", linewidth = 1) +
    geom_text(aes(label = ifelse(Cointegrated,
                                  paste0("beta=", Beta_LR), "N.S.")),
              size = 3.5) +
    scale_fill_manual(values = c("TRUE" = "#4CAF50", "FALSE" = "#FFCDD2")) +
    labs(title = "Cointegration: CBOT vs Local Producer Prices (Johansen, 5%)",
         subtitle = "FAOSTAT annual USD/tonne data",
         x = NULL, y = NULL) +
    theme_minimal(base_size = 12) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
  ggsave(file.path(OUTPUT_DIR, "fig_ecm_cointegration.png"),
         p1, width = 10, height = 5, dpi = 150)
}

# 6.2 ECM parameters
if (nrow(ecm_params) > 0) {
  ecm_long <- ecm_params %>%
    select(Country, Commodity, Beta_LongRun, Alpha_Speed) %>%
    pivot_longer(cols = c(Beta_LongRun, Alpha_Speed),
                 names_to = "Parameter", values_to = "Value") %>%
    filter(!is.na(Value))

  p2 <- ggplot(ecm_long,
               aes(x = paste(Country, Commodity, sep = "\n"),
                   y = Value, fill = Parameter)) +
    geom_col(position = "dodge", width = 0.7) +
    facet_wrap(~ Parameter, scales = "free_y",
               labeller = labeller(Parameter = c(
                 "Beta_LongRun" = "Long-run elasticity (beta)",
                 "Alpha_Speed" = "Speed of adjustment (alpha)"))) +
    scale_fill_manual(values = c("Beta_LongRun" = "#2196F3",
                                  "Alpha_Speed" = "#FF5722")) +
    labs(title = "ECM Parameters (FAOSTAT Real Data)",
         x = NULL, y = "Coefficient") +
    theme_minimal(base_size = 11) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "none")
  ggsave(file.path(OUTPUT_DIR, "fig_ecm_parameters.png"),
         p2, width = 12, height = 5, dpi = 150)
}

# 6.3 Impulse response (impact simulation)
if (nrow(impact_results) > 0) {
  p3 <- ggplot(impact_results,
               aes(x = Horizon_Years, y = Cumulative_Effect_Pct,
                   color = Country, linetype = Commodity)) +
    geom_line(linewidth = 0.8) +
    geom_hline(data = impact_results %>%
                 filter(Horizon_Years == 1) %>%
                 distinct(Country, Commodity, LongRun_Effect_Pct),
               aes(yintercept = LongRun_Effect_Pct),
               linetype = "dotted", alpha = 0.3) +
    facet_wrap(~ Commodity, scales = "free_y") +
    labs(title = "Impulse Response: 10% CBOT Price Shock -> Local Price Impact",
         subtitle = "Based on FAOSTAT annual producer prices (USD/tonne)",
         x = "Years after shock", y = "Cumulative effect (%)") +
    theme_minimal(base_size = 12)
  ggsave(file.path(OUTPUT_DIR, "fig_ecm_impulse_response.png"),
         p3, width = 12, height = 5, dpi = 150)
}

# 6.4 Price pairs (log prices over time)
if (nrow(pp_filtered) > 0 && nrow(ecm_params) > 0) {
  # Select top cointegrated pairs for the plot
  top_pairs <- ecm_params %>%
    filter(!is.na(Beta_LongRun)) %>%
    arrange(desc(abs(Beta_LongRun))) %>%
    head(6)

  plot_data <- pp_filtered %>%
    inner_join(top_pairs[, c("Country", "Commodity")],
               by = c("Country", "Commodity")) %>%
    group_by(Country, Commodity) %>%
    mutate(Local_Norm = Local_Price / first(Local_Price) * 100,
           CBOT_Norm = CBOT_Price / first(CBOT_Price) * 100) %>%
    ungroup() %>%
    pivot_longer(cols = c(Local_Norm, CBOT_Norm),
                 names_to = "Series", values_to = "Index")

  if (nrow(plot_data) > 0) {
    p4 <- ggplot(plot_data,
                  aes(x = Year, y = Index, color = Series)) +
      geom_line(linewidth = 0.7) +
      geom_point(size = 1.2) +
      facet_wrap(~ paste(Country, "-", Commodity), scales = "free_y", ncol = 3) +
      scale_color_manual(values = c("CBOT_Norm" = "#2196F3",
                                     "Local_Norm" = "#F44336"),
                         labels = c("CBOT", "Local Producer")) +
      labs(title = "Price Co-movement: CBOT vs Local Producer Prices",
           subtitle = "FAOSTAT annual data, normalized (base year = 100)",
           x = NULL, y = "Price Index") +
      theme_minimal(base_size = 11) +
      theme(legend.position = "bottom")
    ggsave(file.path(OUTPUT_DIR, "fig_ecm_price_pairs.png"),
           p4, width = 14, height = 8, dpi = 150)
  }
}

# =====================================================================
# 7. SUMMARY
# =====================================================================
cat("\n================================================================\n")
cat("ECM ANALYSIS COMPLETE (FAOSTAT REAL DATA)\n")
cat("================================================================\n\n")

cat(sprintf("Total pairs tested: %d\n", nrow(coint_results)))
cat(sprintf("Cointegrated (5%%): %d\n", sum(coint_results$Cointegrated)))
if (nrow(ecm_params) > 0) {
  cat(sprintf("Beta range: %.3f to %.3f\n",
              min(ecm_params$Beta_LongRun, na.rm = TRUE),
              max(ecm_params$Beta_LongRun, na.rm = TRUE)))
  cat(sprintf("Alpha range: %.4f to %.4f\n",
              min(ecm_params$Alpha_Speed, na.rm = TRUE),
              max(ecm_params$Alpha_Speed, na.rm = TRUE)))
  cat(sprintf("Half-life range: %.1f to %.1f years\n",
              min(ecm_params$HalfLife_Years, na.rm = TRUE),
              max(ecm_params$HalfLife_Years, na.rm = TRUE)))
}
cat("\nOutput files saved to:", OUTPUT_DIR, "\n")
cat("================================================================\n")
