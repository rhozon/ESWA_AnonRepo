########################################################################
# prepare_lstm_data.R — Export prepared data for LSTM Python script
########################################################################
source(file.path(Sys.getenv("USERPROFILE"), "OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/scripts/utils.R"))

dt <- load_and_prepare_data()

export <- data.frame(Date = dt$Date)
for (com in COMMS) {
  export[[paste0("ret_", com)]]   <- dt[[paste0("ret_", com)]]
  export[[paste0("break_", com)]] <- as.integer(dt[[paste0("break_", com)]])
}

out_path <- file.path(OUTPUT_DIR, "lstm_data.csv")
write.csv(export, out_path, row.names = FALSE)
cat("Exported", nrow(export), "rows to", out_path, "\n")
