########################################################################
# download_extended_data.R — Download Extended Commodity Data
#
# Downloads all 8 tickers from Yahoo Finance:
#   ZC=F (Corn), ZO=F (Oats), KE=F (KC HRW Wheat), ZR=F (Rice),
#   GF=F (Feeder Cattle), ZS=F (Soybeans), ZM=F (Soybean Meal),
#   ZL=F (Soybean Oil)
#
# Also fixes Rice (ZR=F) data outlier and runs descriptive analysis.
########################################################################

suppressPackageStartupMessages({
  library(quantmod)
  library(data.table)
  library(zoo)
  library(dplyr)
  library(ggplot2)
})

BASE_DIR   <- file.path(Sys.getenv("USERPROFILE"),
                        "OneDrive - Grupo Marista", "Doutorado",
                        "Artigo - Early Warnings for food security",
                        "commodity_regime_project")
DATA_DIR   <- file.path(BASE_DIR, "data")
OUTPUT_DIR <- file.path(BASE_DIR, "output")

dir.create(DATA_DIR, showWarnings = FALSE, recursive = TRUE)
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

cat("================================================================\n")
cat("EXTENDED COMMODITY DATA DOWNLOAD\n")
cat("================================================================\n\n")

# =====================================================================
# 1. DOWNLOAD ALL TICKERS
# =====================================================================
tickers <- c(
  "ZC=F",   # Corn
  "ZO=F",   # Oats
  "KE=F",   # KC HRW Wheat
  "ZR=F",   # Rough Rice
  "GF=F",   # Feeder Cattle
  "ZS=F",   # Soybeans
  "ZM=F",   # Soybean Meal
  "ZL=F"    # Soybean Oil
)

names_map <- c(
  "ZC=F" = "Corn",
  "ZO=F" = "Oats",
  "KE=F" = "KC_HRW_Wheat",
  "ZR=F" = "Rough_Rice",
  "GF=F" = "Feeder_Cattle",
  "ZS=F" = "Soybeans",
  "ZM=F" = "Soybean_Meal",
  "ZL=F" = "Soybean_Oil"
)

start_date <- "2010-01-01"
end_date   <- Sys.Date()

all_data <- list()
download_info <- data.frame()

for (tk in tickers) {
  name <- names_map[tk]
  cat(sprintf("Downloading %s (%s)... ", name, tk))

  result <- tryCatch({
    getSymbols(tk, src = "yahoo", from = start_date, to = end_date,
               auto.assign = FALSE, warnings = FALSE)
  }, error = function(e) {
    cat(sprintf("FAILED: %s\n", e$message))
    NULL
  })

  if (!is.null(result) && nrow(result) > 100) {
    # Extract adjusted close
    adj_col <- grep("Adjusted|Close", colnames(result), value = TRUE)
    if (length(adj_col) > 0) {
      prices <- as.numeric(coredata(result[, adj_col[length(adj_col)]]))
      dates  <- index(result)

      all_data[[name]] <- data.frame(Date = dates, Price = prices,
                                      stringsAsFactors = FALSE)
      cat(sprintf("OK (%d obs, %s to %s)\n",
                  nrow(result), min(dates), max(dates)))

      download_info <- rbind(download_info, data.frame(
        Ticker = tk, Name = name, N_Obs = nrow(result),
        Start = as.character(min(dates)), End = as.character(max(dates)),
        Min_Price = round(min(prices, na.rm = TRUE), 2),
        Max_Price = round(max(prices, na.rm = TRUE), 2),
        stringsAsFactors = FALSE))
    } else {
      cat("FAILED: no price column found\n")
    }
  } else if (!is.null(result)) {
    cat(sprintf("SKIPPED: only %d observations\n", nrow(result)))
  }
}

cat(sprintf("\nDownloaded %d/%d tickers.\n", length(all_data), length(tickers)))

# =====================================================================
# 2. FIX RICE OUTLIER
# =====================================================================
if ("Rough_Rice" %in% names(all_data)) {
  cat("\n--- Fixing Rice (ZR=F) outlier ---\n")

  rice <- all_data[["Rough_Rice"]]
  rice_prices <- rice$Price

  # Detect outliers via log-return method
  log_ret <- c(NA, diff(log(rice_prices)))
  ret_mu <- mean(log_ret, na.rm = TRUE)
  ret_sd <- sd(log_ret, na.rm = TRUE)

  # Flag extreme returns (|r| > 5*sd — very extreme)
  outlier_idx <- which(abs(log_ret - ret_mu) > 5 * ret_sd)

  if (length(outlier_idx) > 0) {
    cat(sprintf("  Found %d extreme observations:\n", length(outlier_idx)))
    for (oi in outlier_idx) {
      cat(sprintf("    %s: price=%.2f, return=%.4f (%.1f sd)\n",
                  rice$Date[oi], rice_prices[oi], log_ret[oi],
                  abs(log_ret[oi] - ret_mu) / ret_sd))

      # Fix by interpolation
      before <- if (oi > 1) rice_prices[oi - 1] else rice_prices[oi + 1]
      after  <- if (oi < length(rice_prices)) rice_prices[oi + 1] else rice_prices[oi - 1]
      rice_prices[oi] <- (before + after) / 2
      cat(sprintf("    Fixed: interpolated to %.2f\n", rice_prices[oi]))
    }
    all_data[["Rough_Rice"]]$Price <- rice_prices
  } else {
    # Also check for obvious level shifts
    # Look for prices that deviate > 50% from 20-day rolling median
    roll_med <- zoo::rollapply(rice_prices, 20, median, fill = NA, align = "center")
    ratio <- abs(rice_prices / roll_med - 1)
    outlier_idx2 <- which(ratio > 0.5 & !is.na(ratio))

    if (length(outlier_idx2) > 0) {
      cat(sprintf("  Found %d level-shift outliers:\n", length(outlier_idx2)))
      for (oi in outlier_idx2) {
        cat(sprintf("    %s: price=%.2f, median=%.2f, ratio=%.2f\n",
                    rice$Date[oi], rice_prices[oi], roll_med[oi], ratio[oi]))
        rice_prices[oi] <- roll_med[oi]
        cat(sprintf("    Fixed: replaced with rolling median %.2f\n", roll_med[oi]))
      }
      all_data[["Rough_Rice"]]$Price <- rice_prices
    } else {
      cat("  No extreme outliers detected.\n")
    }
  }
}

# =====================================================================
# 3. SAVE COMBINED DATA
# =====================================================================
# Find common dates
all_dates <- Reduce(intersect, lapply(all_data, function(x) x$Date))
all_dates <- sort(as.Date(all_dates, origin = "1970-01-01"))

cat(sprintf("\nCommon date range: %s to %s (%d trading days)\n",
            min(all_dates), max(all_dates), length(all_dates)))

combined <- data.frame(Date = all_dates)
for (name in names(all_data)) {
  dd <- all_data[[name]]
  dd$Date <- as.Date(dd$Date)
  merged <- merge(combined, dd, by = "Date", all.x = TRUE)
  combined[[name]] <- merged$Price
}

# Forward-fill NAs
for (col in names(all_data)) {
  combined[[col]] <- na.locf(combined[[col]], na.rm = FALSE)
  combined[[col]] <- na.locf(combined[[col]], fromLast = TRUE, na.rm = FALSE)
}

write.csv(combined,
          file.path(DATA_DIR, "commodity_prices_extended.csv"),
          row.names = FALSE)

cat(sprintf("Saved combined data: %d obs, %d commodities\n",
            nrow(combined), ncol(combined) - 1))

# =====================================================================
# 4. DESCRIPTIVE STATISTICS
# =====================================================================
cat("\n================================================================\n")
cat("DESCRIPTIVE STATISTICS\n")
cat("================================================================\n\n")

desc_stats <- data.frame()
ROLLING_WINDOW <- 63
SPIKE_THRESH <- 2.5

for (name in names(all_data)) {
  dd <- all_data[[name]]
  prices <- dd$Price
  ret <- c(NA, diff(log(prices)))
  ret <- ret[!is.na(ret)]

  # Rolling volatility and break detection
  if (length(ret) > ROLLING_WINDOW) {
    rsd <- zoo::rollapply(ret, ROLLING_WINDOW, sd, fill = NA, align = "right")
    rmn <- zoo::rollapply(ret, ROLLING_WINDOW, mean, fill = NA, align = "right")
    spk <- abs(ret - rmn) > SPIKE_THRESH * rsd
    spk[is.na(spk)] <- FALSE
    break_rate <- mean(spk) * 100
  } else {
    break_rate <- NA
  }

  desc_stats <- rbind(desc_stats, data.frame(
    Commodity = name,
    N_Obs = length(ret),
    Start = as.character(min(dd$Date)),
    End = as.character(max(dd$Date)),
    Mean_Return = round(mean(ret, na.rm = TRUE) * 100, 4),
    SD_Return = round(sd(ret, na.rm = TRUE) * 100, 4),
    Skewness = round(moments::skewness(ret) %||% NA, 3),
    Kurtosis = round(moments::kurtosis(ret) %||% NA, 3),
    Min_Return = round(min(ret, na.rm = TRUE) * 100, 2),
    Max_Return = round(max(ret, na.rm = TRUE) * 100, 2),
    Break_Rate_Pct = round(break_rate, 2),
    stringsAsFactors = FALSE))
}

# Handle case where moments package isn't available
tryCatch({
  library(moments)
  for (i in 1:nrow(desc_stats)) {
    name <- desc_stats$Commodity[i]
    dd <- all_data[[name]]
    ret <- diff(log(dd$Price))
    desc_stats$Skewness[i] <- round(skewness(ret), 3)
    desc_stats$Kurtosis[i] <- round(kurtosis(ret), 3)
  }
}, error = function(e) {
  cat("Note: moments package not available, skewness/kurtosis set to NA\n")
})

print(desc_stats)

write.csv(desc_stats,
          file.path(OUTPUT_DIR, "table_extended_descriptive.csv"),
          row.names = FALSE)

write.csv(download_info,
          file.path(OUTPUT_DIR, "table_download_info.csv"),
          row.names = FALSE)

cat("\nResults saved.\n")
cat("Done.\n")
