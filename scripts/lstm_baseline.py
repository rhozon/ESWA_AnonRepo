"""
lstm_baseline.py — LSTM Baseline via PyTorch

Walk-forward LSTM for commodity return prediction.
Same protocol as R scripts: TRAIN_WIN=504, REFIT_EVERY=126.
Compares LSTM break detection F1 with XGB-Base.

Usage: python lstm_baseline.py
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
BASE_DIR = os.path.join(os.environ.get("USERPROFILE", ""),
                        "OneDrive - Grupo Marista", "Doutorado",
                        "Artigo - Early Warnings for food security",
                        "commodity_regime_project")
DATA_DIR = os.path.join(BASE_DIR, "output")  # lstm_data.csv is in output/
OUT_DIR  = os.path.join(BASE_DIR, "output")

TRAIN_WIN   = 504
REFIT_EVERY = 126
SEQ_LEN     = 20        # lookback window for LSTM
HIDDEN_DIM  = 32
NUM_LAYERS  = 2
DROPOUT     = 0.2
LR          = 0.001
EPOCHS      = 25
BATCH_SIZE  = 64
KAPPA       = 2.5
ROLLING_WIN = 63
SPIKE_THRESH = 2.5
TOL          = 5         # break matching tolerance

COMMS = ["Corn", "Oats", "KC_HRW_Wheat", "Rough_Rice",
         "Feeder_Cattle", "Soybeans", "Soybean_Meal", "Soybean_Oil"]

torch.manual_seed(42)
np.random.seed(42)

# =====================================================================
# 2. LSTM MODEL
# =====================================================================
class LSTMModel(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=HIDDEN_DIM,
                 num_layers=NUM_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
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


def evaluate_breaks(predicted, actual, tol=TOL):
    """Match predicted/actual breaks within tolerance. Mirrors R evaluate_breaks()."""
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
print("LSTM BASELINE — PyTorch Walk-Forward")
print("=" * 60)

data_path = os.path.join(DATA_DIR, "lstm_data.csv")
if not os.path.exists(data_path):
    print(f"ERROR: {data_path} not found. Run prepare_lstm_data.R first.")
    exit(1)

df = pd.read_csv(data_path)
print(f"Data loaded: {len(df)} observations")

# =====================================================================
# 5. WALK-FORWARD EVALUATION
# =====================================================================
results = []

for com in COMMS:
    print(f"\n{'='*40}")
    print(f"COMMODITY: {com}")
    print(f"{'='*40}")

    ret = df[f"ret_{com}"].values.astype(np.float32)
    brk = df[f"break_{com}"].values.astype(bool)
    n_total = len(ret)

    # Replace NaN with 0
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

        # Normalize training data
        mu = train_ret.mean()
        sigma = train_ret.std()
        if sigma < 1e-10:
            sigma = 1.0
        train_norm = (train_ret - mu) / sigma

        # Create sequences
        X_train, y_train = create_sequences(train_norm, SEQ_LEN)
        if len(X_train) < BATCH_SIZE:
            continue

        # PyTorch tensors
        X_t = torch.FloatTensor(X_train)
        y_t = torch.FloatTensor(y_train)
        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

        # Train LSTM
        model = LSTMModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        criterion = nn.MSELoss()

        model.train()
        for epoch in range(EPOCHS):
            for xb, yb in loader:
                optimizer.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()

        # Predict test period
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

        if (ri + 1) % 3 == 0 or ri == 0:
            print(f"  [{ri+1}/{len(refit_points)}] done")

    # Evaluate
    valid = ~np.isnan(predictions)
    if valid.sum() < 100:
        print(f"  WARNING: only {valid.sum()} valid predictions, skipping")
        continue

    act = ret[valid]
    prd = predictions[valid]
    brk_v = brk[valid]
    n_valid = len(act)

    rmse = float(np.sqrt(np.mean((act - prd) ** 2)))
    mae = float(np.mean(np.abs(act - prd)))

    # Rolling std for break detection
    roll_std = pd.Series(act).rolling(ROLLING_WIN, min_periods=10).std().values
    resid_abs = np.abs(act - prd)

    # Detect breaks
    pred_brk = resid_abs > KAPPA * roll_std
    pred_brk = np.nan_to_num(pred_brk, nan=False).astype(bool)

    ev = evaluate_breaks(pred_brk, brk_v)

    print(f"  RMSE={rmse:.5f}, MAE={mae:.5f}")
    print(f"  P={ev['prec']:.3f}, R={ev['rec']:.3f}, F1={ev['f1']:.3f}, "
          f"Lead={ev['lead']}")

    results.append({
        "Commodity": com,
        "Model": "LSTM",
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
# 6. SAVE RESULTS
# =====================================================================
if results:
    res_df = pd.DataFrame(results)
    out_path = os.path.join(OUT_DIR, "table_lstm_results.csv")
    res_df.to_csv(out_path, index=False)
    print(f"\n{'='*60}")
    print("LSTM RESULTS SUMMARY")
    print(f"{'='*60}")
    print(res_df.to_string(index=False))

    # Average
    avg_rmse = res_df["RMSE"].mean()
    avg_f1 = res_df["F1"].mean()
    print(f"\nAverage: RMSE={avg_rmse:.5f}, F1={avg_f1:.3f}")
    print(f"\nSaved to {out_path}")
else:
    print("No results to save.")

print("\nDone.")
