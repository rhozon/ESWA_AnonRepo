# Anonymous Code Repository — ESWA Submission

This repository accompanies the manuscript:

> A Regime-Aware Hybrid Framework for Anomaly Detection in Non-Stationary
> Financial Time Series: Integrating Mixture-of-Experts with Markov Gating,
> Adaptive Conformal Inference, and Cross-Market Transmission

submitted (under double-blind review) to *Expert Systems with Applications*.

Authors are intentionally not listed; they will be revealed upon acceptance.

## Contents

```
scripts/                R and Python scripts (~10,800 lines)
  utils.R                          — common helpers
  hybrid_model_v2.R / v3.R         — Regime-Aware XGBoost training
  moe_model.R                      — MoE with Markov gating
  moe_optimization.R               — MoE hyperparameter sweep
  conformal_prediction.R           — split conformal baseline
  conformal_aci.R                  — Adaptive Conformal Inference
  ecm_model.R                      — annual-frequency ECM (Apdx. B.1)
  ecm_model_monthly.R              — monthly Chow-Lin ECM (Tab. 7)
  ecm_precrisis_v2.R               — pre-crisis subsample with block bootstrap
  ecm_oos_validation.R             — pseudo-OOS ECM checks
  case_study_2022.R                — 2022 KC HRW wheat case study
  break_sensitivity.R              — composite vs structural-only anomaly defs
  robustness_analysis.R            — windows, embargo, horizons, K-fold TSCV
  dual_reporting.R                 — performance reporting helpers
  ffnn_baseline.R                  — feed-forward NN benchmark
  lstm_optuna.py                   — Optuna-tuned LSTM (PyTorch)
  prepare_lstm_data.R              — feature/label assembly for LSTM
  download_extended_data.R         — Yahoo Finance ingestion
  regenerate_figures.R             — Figs. 2-5 R chunks
  regenerate_fig2_v2.R             — Fig. 2 with theme_bw + Okabe-Ito
  graphical_abstract.py            — graphical abstract (matplotlib)

data/                   commodity prices and FAOSTAT producer prices
  commodity_prices.csv             — daily CBOT futures, 8 series
  cbot_monthly.csv                 — monthly CBOT averages
  cbot_extended_annual.csv         — annual CBOT averages
  faostat_producer_prices.csv.gz   — FAOSTAT panel (public domain)

output/                 result tables (CSVs) + log files
                        Note: figure PDFs/PNGs not included to keep size small
                        — re-generate with regenerate_figures.R.

REPRODUCIBILITY.md      runtime, package versions, random seeds
README.md               this file
LICENSE                 MIT
```

## Hardware / runtime

- 16 GB RAM workstation, no GPU required
- ~48 hours wall-clock for full pipeline across 8 series and 10 model
  configurations (single-threaded except for parallelizable steps)
- Block-bootstrap pre-crisis ECM (`ecm_precrisis_v2.R`): ~10 minutes

## Quick reproduction

```bash
# 1. Build features + labels
Rscript scripts/utils.R

# 2. Walk-forward training (RA-XGB ablation)
Rscript scripts/hybrid_model_v3.R

# 3. MoE with Markov gating
Rscript scripts/moe_model.R

# 4. Conformal prediction + ACI
Rscript scripts/conformal_aci.R

# 5. ECM (monthly, Chow-Lin)
Rscript scripts/ecm_model_monthly.R

# 6. Pre-crisis ECM (block bootstrap)
Rscript scripts/ecm_precrisis_v2.R

# 7. Robustness checks
Rscript scripts/robustness_analysis.R

# 8. Figures
Rscript scripts/regenerate_figures.R
```

LSTM module (Python 3.14):
```bash
python scripts/lstm_optuna.py
```

## License

MIT (see LICENSE file).
