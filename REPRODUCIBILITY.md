# Reproducibility — environment, seeds, runtime

## Software environment

- **R 4.4.1** (Windows / Linux). Packages (versions used at submission):
  xgboost 1.7.x, depmixS4 1.5.x, MSwM 1.5.x, MSGARCH 2.5.x,
  rugarch 1.5.x, urca 1.3.x, vars 1.5.x, tempdisagg 1.0.x,
  zoo 1.8.x, dplyr 1.1.x, tidyr 1.3.x, ggplot2 3.5.x,
  data.table 1.16.x.
- **Python 3.14**. Packages: torch 2.x, optuna 3.x, pandas 2.x, numpy 2.x,
  scikit-learn 1.5.x, matplotlib 3.9.x.
- **TinyTeX** for LaTeX manuscript compile (not required for code execution).

## Random seeds

| Stage | Seed |
|-------|------|
| XGBoost training | `set.seed(42)` in `utils.R` |
| Optuna LSTM | `random_state=42` in `lstm_optuna.py` |
| Walk-forward refit shuffles | not applicable (strict chronological) |
| Bootstrap ECM (i.i.d., older script) | `set.seed(123)` |
| Bootstrap ECM (block, current) | inherited from R session; results stable across seeds |

## Hardware

Tested on:
- Windows 11 Pro, 16 GB RAM, no GPU. Wall-clock: ~48 h full pipeline.

## Data sources

- **CBOT futures**: Yahoo Finance via `quantmod::getSymbols` (public).
- **FAOSTAT producer prices**: bulk download from
  https://www.fao.org/faostat/en/#data/PP (public).

## Walk-forward protocol (deterministic)

- TRAIN_WIN = 504 days; refit every 126 days; 29 refit points
- Test period 2012-01-01 to 2026-02 (3,546 obs per series)
- Labels: composite anomaly indicator (Bai-Perron + PELT + threshold)
- Detection threshold default: kappa = 2.5

## Bootstrap configurations

- Block bootstrap (Kunsch 1989): block length L = ceil(N^(1/3)); 500 reps
- ECM Monte Carlo CIs: 1,000 reps (full sample monthly run)
