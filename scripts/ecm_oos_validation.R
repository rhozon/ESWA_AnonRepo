########################################################################
# ecm_oos_validation.R — Out-of-Sample ECM Validation
#
# Estimates ECM on 2000-2020 data, compares with full-sample
# (2000-2024) to validate stability of transmission parameters.
########################################################################

source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

suppressPackageStartupMessages({
  library(urca)
  library(vars)
  library(tseries)
  library(quantmod)
})

cat("================================================================\n")
cat("ECM OUT-OF-SAMPLE VALIDATION\n")
cat("================================================================\n\n")

# =====================================================================
# 1. LOAD DATA
# =====================================================================
cbot_extended_file <- file.path(DATA_DIR, "cbot_extended_annual.csv")
cbot_annual <- read.csv(cbot_extended_file, stringsAsFactors = FALSE)

faostat_file <- file.path(DATA_DIR, "faostat_producer_prices.csv")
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
pp_usd <- pp_usd[item %in% names(item_map)]
pp_usd$Commodity <- item_map[pp_usd$item]

pp_local <- data.frame(
  Country = pp_usd$area, Commodity = pp_usd$Commodity,
  Year = as.integer(pp_usd$year),
  Local_Price = as.numeric(pp_usd$value),
  stringsAsFactors = FALSE
)
pp_local <- pp_local[!is.na(pp_local$Local_Price) & pp_local$Local_Price > 0, ]

pp_merged <- merge(pp_local, cbot_annual[, c("Year", "Commodity", "CBOT_Price")],
                   by = c("Year", "Commodity"), all.x = TRUE)
pp_merged <- pp_merged[!is.na(pp_merged$CBOT_Price), ]

# =====================================================================
# 2. DEFINE PAIRS (same as ecm_model.R — pairs with economically
#    meaningful error correction from main paper Table 7)
# =====================================================================
focal_pairs <- data.frame(
  Country = c("Paraguay", "Paraguay", "South Africa", "Paraguay",
              "South Africa", "Brazil", "Egypt", "Pakistan", "Egypt"),
  Commodity = c("Soybeans", "Corn", "Corn", "KC_HRW_Wheat",
                "Soybeans", "Soybeans", "KC_HRW_Wheat", "KC_HRW_Wheat", "Corn"),
  stringsAsFactors = FALSE
)

# =====================================================================
# 3. RUN ECM: FULL-SAMPLE vs OOS (2000-2020)
# =====================================================================
cat("--- Estimating ECM on full sample (2000-2024) and OOS (2000-2020) ---\n\n")

oos_results <- data.frame()

run_ecm <- function(sub_data, label) {
  log_local <- log(sub_data$Local_Price)
  log_cbot  <- log(sub_data$CBOT_Price)
  n_obs <- length(log_local)

  if (n_obs < 15) {
    return(list(cointegrated = FALSE, alpha = NA, beta = NA,
                gamma = NA, half_life = NA, n_obs = n_obs))
  }

  jo <- tryCatch({
    y_mat <- cbind(log_local, log_cbot)
    ca.jo(y_mat, type = "trace", ecdet = "const", K = 2)
  }, error = function(e) NULL)

  if (is.null(jo)) {
    return(list(cointegrated = FALSE, alpha = NA, beta = NA,
                gamma = NA, half_life = NA, n_obs = n_obs))
  }

  trace_r0 <- jo@teststat[2]
  cval_r0  <- jo@cval[2, 2]
  cointegrated <- trace_r0 > cval_r0
  beta_lr <- -(jo@V[2, 1] / jo@V[1, 1])

  if (!cointegrated) {
    return(list(cointegrated = FALSE, alpha = NA, beta = beta_lr,
                gamma = NA, half_life = NA, n_obs = n_obs))
  }

  ecm_fit <- tryCatch({
    vecm <- cajorls(jo, r = 1)
    alpha_speed <- vecm$rlm$coefficients["ect1", 1]
    coef_names <- rownames(vecm$rlm$coefficients)
    gamma_idx <- grep("log_cbot.dl", coef_names)
    gamma_sr <- if (length(gamma_idx) > 0) {
      vecm$rlm$coefficients[gamma_idx[1], 1]
    } else NA

    half_life <- if (alpha_speed >= 0) {
      NA
    } else if (alpha_speed > -1) {
      log(0.5) / log(1 + alpha_speed)
    } else if (alpha_speed > -2) {
      log(0.5) / log(abs(1 + alpha_speed))
    } else NA

    list(cointegrated = TRUE, alpha = alpha_speed, beta = beta_lr,
         gamma = gamma_sr, half_life = half_life, n_obs = n_obs)
  }, error = function(e) {
    list(cointegrated = TRUE, alpha = NA, beta = beta_lr,
         gamma = NA, half_life = NA, n_obs = n_obs)
  })

  ecm_fit
}

for (i in 1:nrow(focal_pairs)) {
  cty <- focal_pairs$Country[i]
  com <- focal_pairs$Commodity[i]

  sub_all <- pp_merged %>%
    filter(Country == cty, Commodity == com) %>%
    arrange(Year)

  sub_oos <- sub_all %>% filter(Year <= 2020)

  cat(sprintf("  %s - %s:\n", cty, com))

  # Full sample
  res_full <- run_ecm(sub_all, "Full")
  # OOS sample
  res_oos <- run_ecm(sub_oos, "OOS")

  oos_results <- rbind(oos_results, data.frame(
    Country = cty, Commodity = com,
    # Full sample
    Full_N = res_full$n_obs,
    Full_Coint = res_full$cointegrated,
    Full_Alpha = round(res_full$alpha, 4),
    Full_Beta = round(res_full$beta, 3),
    Full_Gamma = round(res_full$gamma, 4),
    Full_HL = round(res_full$half_life, 1),
    # OOS sample (2000-2020)
    OOS_N = res_oos$n_obs,
    OOS_Coint = res_oos$cointegrated,
    OOS_Alpha = round(res_oos$alpha, 4),
    OOS_Beta = round(res_oos$beta, 3),
    OOS_Gamma = round(res_oos$gamma, 4),
    OOS_HL = round(res_oos$half_life, 1),
    stringsAsFactors = FALSE
  ))

  cat(sprintf("    Full (n=%d): coint=%s, beta=%.3f, alpha=%.4f, HL=%.1f\n",
              res_full$n_obs, res_full$cointegrated,
              ifelse(is.na(res_full$beta), 0, res_full$beta),
              ifelse(is.na(res_full$alpha), 0, res_full$alpha),
              ifelse(is.na(res_full$half_life), Inf, res_full$half_life)))
  cat(sprintf("    OOS  (n=%d): coint=%s, beta=%.3f, alpha=%.4f, HL=%.1f\n",
              res_oos$n_obs, res_oos$cointegrated,
              ifelse(is.na(res_oos$beta), 0, res_oos$beta),
              ifelse(is.na(res_oos$alpha), 0, res_oos$alpha),
              ifelse(is.na(res_oos$half_life), Inf, res_oos$half_life)))
}

# =====================================================================
# 4. COMPUTE STABILITY METRICS
# =====================================================================
cat("\n================================================================\n")
cat("PARAMETER STABILITY: Full-Sample vs OOS (2000-2020)\n")
cat("================================================================\n\n")

# Filter to pairs where both samples are cointegrated
stable <- oos_results %>%
  filter(Full_Coint == TRUE, OOS_Coint == TRUE,
         !is.na(Full_Beta), !is.na(OOS_Beta))

if (nrow(stable) > 0) {
  stable <- stable %>%
    mutate(
      Beta_Change_Pct = round(100 * abs(Full_Beta - OOS_Beta) / abs(Full_Beta), 1),
      Alpha_Change_Pct = round(100 * abs(Full_Alpha - OOS_Alpha) / abs(Full_Alpha), 1),
      HL_Change_Pct = round(100 * abs(Full_HL - OOS_HL) / abs(Full_HL), 1)
    )

  cat("Per-pair stability:\n")
  print(stable[, c("Country", "Commodity",
                    "Full_Beta", "OOS_Beta", "Beta_Change_Pct",
                    "Full_Alpha", "OOS_Alpha", "Alpha_Change_Pct",
                    "Full_HL", "OOS_HL", "HL_Change_Pct")])

  cat(sprintf("\nAvg beta change: %.1f%%\n", mean(stable$Beta_Change_Pct, na.rm = TRUE)))
  cat(sprintf("Avg alpha change: %.1f%%\n", mean(stable$Alpha_Change_Pct, na.rm = TRUE)))
  cat(sprintf("Avg HL change: %.1f%%\n", mean(stable$HL_Change_Pct, na.rm = TRUE)))

  # Correlation between full and OOS betas
  beta_cor <- cor(stable$Full_Beta, stable$OOS_Beta, use = "complete.obs")
  cat(sprintf("Correlation(Full_Beta, OOS_Beta): %.3f\n", beta_cor))
}

# =====================================================================
# 5. SAVE RESULTS
# =====================================================================
write.csv(oos_results, file.path(OUTPUT_DIR, "table_ecm_oos_validation.csv"),
          row.names = FALSE)

cat("\n================================================================\n")
cat("ECM OUT-OF-SAMPLE VALIDATION COMPLETE\n")
cat("================================================================\n")
cat("Output: table_ecm_oos_validation.csv\n")
