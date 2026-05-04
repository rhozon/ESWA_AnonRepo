"""
lstm_optuna.py — Optuna-Tuned LSTM Baseline via PyTorch

Bayesian hyperparameter optimization using Optuna on the first walk-forward
window, then full walk-forward evaluation with best parameters.
Same protocol as R scripts: TRAIN_WIN=504, REFIT_EVERY=126.

Search space:
  - hidden_dim: [16, 32, 64, 128]
  - num_layers: [1, 2, 3]
  - learning_rate: [1e-4, 1e-2] (log-uniform)
  - dropout: [0.0, 0.5]
  - epochs: [25, 50, 100]
  - seq_len: [5, 10, 20, 30]
  - batch_size: [32, 64, 128]

Objective: minimize validation RMSE on the first walk-forward split.

Usage: python lstm_optuna.py
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import optuna
from optuna.samplers import TPESampler

warnings.filterwarnings("ignore")

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
BASE_DIR = os.path.join(os.environ.get("USERPROFILE", ""),
                        "OneDrive - Grupo Marista", "Doutorado",
                        "Artigo - Early Warnings for food security",
                        "commodity_regime_project")
DATA_DIR = os.path.join(BASE_DIR, "output")
OUT_DIR  = os.path.join(BASE_DIR, "output")

TRAIN_WIN   = 504
REFIT_EVERY = 126
KAPPA       = 2.5
ROLLING_WIN = 63
SPIKE_THRESH = 2.5
TOL          = 5

COMMS = ["Corn", "Oats", "KC_HRW_Wheat", "Rough_Rice",
         "Feeder_Cattle", "Soybeans", "Soybean_Meal", "Soybean_Oil"]

# Optuna config
N_TRIALS = 50       # number of Optuna trials
VAL_FRAC = 0.2      # validation fraction within first training window

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# =====================================================================
# 2. LSTM MODEL (parameterized)
# =====================================================================
class LSTMModel(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


# =====================================================================
# 3. HELPER FUNCTIONS
# =====================================================================
def create_sequences(returns, seq_len):
    """Create overlapping sequences for LSTM input."""
    X, y = [], []
    for i in range(seq_len, len(returns)):
        X.append(returns[i - seq_len:i])
        y.append(returns[i])
    X = np.array(X).reshape(-1, seq_len, 1)
    y = np.array(y)
    return X, y


def train_lstm(X_train, y_train, hidden_dim, num_layers, dropout, lr, epochs, batch_size):
    """Train an LSTM model and return it."""
    model = LSTMModel(input_dim=1, hidden_dim=hidden_dim,
                      num_layers=num_layers, dropout=dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    X_t = torch.FloatTensor(X_train)
    y_t = torch.FloatTensor(y_train)
    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        drop_last=len(X_train) > batch_size)

    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

    return model


def predict_lstm(model, returns, mu, sigma, seq_len, start_idx, end_idx):
    """Generate predictions for a test period."""
    predictions = np.full(end_idx - start_idx, np.nan)
    model.eval()
    with torch.no_grad():
        for j in range(start_idx, end_idx):
            if j < seq_len:
                continue
            seq = returns[j - seq_len:j]
            seq_norm = (seq - mu) / sigma
            x_in = torch.FloatTensor(seq_norm.reshape(1, seq_len, 1))
            pred_norm = model(x_in).item()
            predictions[j - start_idx] = pred_norm * sigma + mu
    return predictions


def evaluate_breaks(predicted, actual, tol=TOL):
    """Match predicted/actual breaks within tolerance."""
    actual_idx = np.where(actual)[0]
    pred_idx = np.where(predicted)[0]

    if len(actual_idx) == 0 or len(pred_idx) == 0:
        return {"prec": 0, "rec": 0, "f1": 0, "lead": None,
                "tp": 0, "fp": len(pred_idx), "fn": len(actual_idx)}

    matched_a = np.zeros(len(actual_idx), dtype=bool)
    matched_p = np.zeros(len(pred_idx), dtype=bool)
    leads = []

    for i, ai in enumerate(actual_idx):
        diffs = pred_idx - ai
        within = np.where(np.abs(diffs) <= tol)[0]
        if len(within) > 0:
            matched_a[i] = True
            matched_p[within[0]] = True
            leads.append(-np.min(diffs[within]))

    tp = int(matched_a.sum())
    fn = int((~matched_a).sum())
    fp = int((~matched_p).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    lead = float(np.mean(leads)) if leads else None

    return {"prec": prec, "rec": rec, "f1": f1, "lead": lead,
            "tp": tp, "fp": fp, "fn": fn}


# =====================================================================
# 4. LOAD DATA
# =====================================================================
print("=" * 60)
print("LSTM OPTUNA — Bayesian Hyperparameter Optimization")
print("=" * 60)

data_path = os.path.join(DATA_DIR, "lstm_data.csv")
if not os.path.exists(data_path):
    print(f"ERROR: {data_path} not found. Run prepare_lstm_data.R first.")
    sys.exit(1)

df = pd.read_csv(data_path)
print(f"Data loaded: {len(df)} observations")


# =====================================================================
# 5. OPTUNA OPTIMIZATION (on first walk-forward window, pooled commodities)
# =====================================================================
print("\n" + "=" * 60)
print("PHASE 1: Optuna Hyperparameter Search")
print(f"  Trials: {N_TRIALS}")
print(f"  Train window: {TRAIN_WIN}, Val fraction: {VAL_FRAC}")
print("=" * 60)


def objective(trial):
    """Optuna objective: minimize pooled validation RMSE across commodities."""
    hidden_dim = trial.suggest_categorical("hidden_dim", [16, 32, 64, 128])
    num_layers = trial.suggest_int("num_layers", 1, 3)
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    dropout = trial.suggest_float("dropout", 0.0, 0.5)
    epochs = trial.suggest_categorical("epochs", [25, 50, 100])
    seq_len = trial.suggest_categorical("seq_len", [5, 10, 20, 30])
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])

    all_val_mse = []

    for com in COMMS:
        ret = df[f"ret_{com}"].values.astype(np.float32)
        ret = np.nan_to_num(ret, nan=0.0)

        # Use first training window
        train_data = ret[:TRAIN_WIN]
        n_train = len(train_data)
        n_val = max(30, int(n_train * VAL_FRAC))
        n_tp = n_train - n_val

        train_proper = train_data[:n_tp]
        val_data = train_data[n_tp:]

        # Normalize
        mu = train_proper.mean()
        sigma = train_proper.std()
        if sigma < 1e-10:
            sigma = 1.0
        train_norm = (train_proper - mu) / sigma

        # Create sequences
        X_train, y_train = create_sequences(train_norm, seq_len)
        if len(X_train) < batch_size:
            return float("inf")

        # Train
        torch.manual_seed(SEED)
        model = train_lstm(X_train, y_train, hidden_dim, num_layers,
                           dropout, lr, epochs, batch_size)

        # Validate
        model.eval()
        val_preds = []
        val_actuals = []
        with torch.no_grad():
            for j in range(len(val_data)):
                abs_idx = n_tp + j
                if abs_idx < seq_len:
                    continue
                seq = ret[abs_idx - seq_len:abs_idx]
                seq_norm = (seq - mu) / sigma
                x_in = torch.FloatTensor(seq_norm.reshape(1, seq_len, 1))
                pred_norm = model(x_in).item()
                val_preds.append(pred_norm * sigma + mu)
                val_actuals.append(ret[abs_idx])

        if len(val_preds) < 10:
            return float("inf")

        val_mse = np.mean((np.array(val_actuals) - np.array(val_preds)) ** 2)
        all_val_mse.append(val_mse)

    return np.mean(all_val_mse)


# Run Optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
sampler = TPESampler(seed=SEED)
study = optuna.create_study(direction="minimize", sampler=sampler,
                            study_name="lstm_hpo")
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

best = study.best_params
best_val_rmse = np.sqrt(study.best_value)
print(f"\nBest trial RMSE: {best_val_rmse:.6f}")
print(f"Best parameters:")
for k, v in best.items():
    print(f"  {k}: {v}")

# Save best params
params_path = os.path.join(OUT_DIR, "lstm_optuna_best_params.json")
with open(params_path, "w") as f:
    json.dump(best, f, indent=2)
print(f"\nSaved best params to {params_path}")


# =====================================================================
# 6. WALK-FORWARD WITH BEST PARAMS
# =====================================================================
print("\n" + "=" * 60)
print("PHASE 2: Walk-Forward Evaluation with Optuna-Tuned LSTM")
print("=" * 60)

HIDDEN_DIM = best["hidden_dim"]
NUM_LAYERS = best["num_layers"]
LR = best["lr"]
DROPOUT = best["dropout"]
EPOCHS = best["epochs"]
SEQ_LEN = best["seq_len"]
BATCH_SIZE = best["batch_size"]

results = []
results_comparison = []

for com in COMMS:
    print(f"\n{'='*40}")
    print(f"COMMODITY: {com}")
    print(f"{'='*40}")

    ret = df[f"ret_{com}"].values.astype(np.float32)
    brk = df[f"break_{com}"].values.astype(bool)
    n_total = len(ret)
    ret = np.nan_to_num(ret, nan=0.0)

    refit_points = list(range(TRAIN_WIN, n_total - 1, REFIT_EVERY))
    print(f"  {len(refit_points)} refit points")

    predictions = np.full(n_total, np.nan)

    for ri, fp in enumerate(refit_points):
        train_start = max(0, fp - TRAIN_WIN)
        train_end = fp
        test_start = fp + 1
        test_end = min(fp + REFIT_EVERY + 1, n_total)

        if test_start >= n_total:
            break

        train_ret = ret[train_start:train_end]

        mu = train_ret.mean()
        sigma = train_ret.std()
        if sigma < 1e-10:
            sigma = 1.0
        train_norm = (train_ret - mu) / sigma

        X_train, y_train = create_sequences(train_norm, SEQ_LEN)
        if len(X_train) < BATCH_SIZE:
            continue

        torch.manual_seed(SEED + ri)  # reproducible per window
        model = train_lstm(X_train, y_train, HIDDEN_DIM, NUM_LAYERS,
                           DROPOUT, LR, EPOCHS, BATCH_SIZE)

        model.eval()
        with torch.no_grad():
            for j in range(test_start, test_end):
                if j < SEQ_LEN:
                    continue
                seq = ret[j - SEQ_LEN:j]
                seq_norm = (seq - mu) / sigma
                x_in = torch.FloatTensor(seq_norm.reshape(1, SEQ_LEN, 1))
                pred_norm = model(x_in).item()
                predictions[j] = pred_norm * sigma + mu

        if (ri + 1) % 5 == 0 or ri == 0:
            print(f"  [{ri+1}/{len(refit_points)}] done")

    # Evaluate
    valid = ~np.isnan(predictions)
    if valid.sum() < 100:
        print(f"  WARNING: only {valid.sum()} valid predictions, skipping")
        continue

    act = ret[valid]
    prd = predictions[valid]
    brk_v = brk[valid]

    rmse = float(np.sqrt(np.mean((act - prd) ** 2)))
    mae = float(np.mean(np.abs(act - prd)))

    roll_std = pd.Series(act).rolling(ROLLING_WIN, min_periods=10).std().values
    resid_abs = np.abs(act - prd)
    pred_brk = resid_abs > KAPPA * roll_std
    pred_brk = np.nan_to_num(pred_brk, nan=False).astype(bool)

    ev = evaluate_breaks(pred_brk, brk_v)

    print(f"  RMSE={rmse:.5f}, MAE={mae:.5f}")
    print(f"  P={ev['prec']:.3f}, R={ev['rec']:.3f}, F1={ev['f1']:.3f}, "
          f"Lead={ev['lead']}")

    results.append({
        "Commodity": com,
        "Model": "LSTM-Optuna",
        "RMSE": round(rmse, 5),
        "MAE": round(mae, 5),
        "Precision": round(ev["prec"], 3),
        "Recall": round(ev["rec"], 3),
        "F1": round(ev["f1"], 3),
        "Lead": round(ev["lead"], 1) if ev["lead"] is not None else None,
        "TP": ev["tp"],
        "FP": ev["fp"],
        "FN": ev["fn"]
    })


# =====================================================================
# 7. COMPARE WITH BASELINE
# =====================================================================
print("\n" + "=" * 60)
print("COMPARISON: LSTM-Optuna vs LSTM-Baseline")
print("=" * 60)

baseline_path = os.path.join(OUT_DIR, "table_lstm_results.csv")
if os.path.exists(baseline_path):
    baseline = pd.read_csv(baseline_path)
    optuna_df = pd.DataFrame(results)

    for com in COMMS:
        b = baseline[baseline["Commodity"] == com]
        o = optuna_df[optuna_df["Commodity"] == com]
        if len(b) > 0 and len(o) > 0:
            b_rmse = b["RMSE"].values[0]
            o_rmse = o["RMSE"].values[0]
            b_f1 = b["F1"].values[0]
            o_f1 = o["F1"].values[0]
            print(f"\n  {com}:")
            print(f"    RMSE: {b_rmse:.5f} -> {o_rmse:.5f} ({(o_rmse-b_rmse)/b_rmse*100:+.1f}%)")
            print(f"    F1:   {b_f1:.3f} -> {o_f1:.3f} ({(o_f1-b_f1)/b_f1*100:+.1f}%)")

            results_comparison.append({
                "Commodity": com,
                "Baseline_RMSE": b_rmse, "Optuna_RMSE": o_rmse,
                "RMSE_Change_Pct": round((o_rmse - b_rmse) / b_rmse * 100, 2),
                "Baseline_F1": b_f1, "Optuna_F1": o_f1,
                "F1_Change_Pct": round((o_f1 - b_f1) / b_f1 * 100, 2)
            })

# =====================================================================
# 8. SAVE RESULTS
# =====================================================================
if results:
    res_df = pd.DataFrame(results)
    out_path = os.path.join(OUT_DIR, "table_lstm_optuna_results.csv")
    res_df.to_csv(out_path, index=False)
    print(f"\n{'='*60}")
    print("LSTM-OPTUNA RESULTS")
    print(f"{'='*60}")
    print(res_df.to_string(index=False))

    avg_rmse = res_df["RMSE"].mean()
    avg_f1 = res_df["F1"].mean()
    print(f"\nAverage: RMSE={avg_rmse:.5f}, F1={avg_f1:.3f}")
    print(f"\nSaved to {out_path}")

if results_comparison:
    comp_df = pd.DataFrame(results_comparison)
    comp_path = os.path.join(OUT_DIR, "table_lstm_optuna_comparison.csv")
    comp_df.to_csv(comp_path, index=False)
    print(f"Saved comparison to {comp_path}")

# Save Optuna study summary
study_summary = {
    "best_params": best,
    "best_val_rmse": round(best_val_rmse, 6),
    "n_trials": N_TRIALS,
    "baseline_params": {
        "hidden_dim": 32, "num_layers": 2, "dropout": 0.2,
        "lr": 0.001, "epochs": 25, "seq_len": 20, "batch_size": 64
    }
}
summary_path = os.path.join(OUT_DIR, "lstm_optuna_study_summary.json")
with open(summary_path, "w") as f:
    json.dump(study_summary, f, indent=2)
print(f"Saved study summary to {summary_path}")

print("\nDone.")
