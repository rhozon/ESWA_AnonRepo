"""
lstm_moe.py — LSTM-based Mixture-of-Experts with Markov (HMM) Gating

Architecture:
  Two LSTM experts:
    expert_low  — trained with loss weighted by (1 - g_t), specializes in low-vol
    expert_high — trained with loss weighted by g_t, specializes in high-vol

  Gating: g_t = P(high-volatility regime | y_{1:t}) from a 2-state Gaussian HMM

  Combined prediction:
    pred_t = (1 - g_t) * expert_low(x_t) + g_t * expert_high(x_t)

Walk-forward protocol matches existing scripts:
  TRAIN_WIN=504, REFIT_EVERY=126, KAPPA=2.5, TOL=5

Uses Optuna-tuned hyperparameters from lstm_optuna_best_params.json if available,
otherwise falls back to reasonable defaults.

Usage: python lstm_moe.py
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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

TRAIN_WIN    = 504
REFIT_EVERY  = 126
KAPPA        = 2.5
ROLLING_WIN  = 63
SPIKE_THRESH = 2.5
TOL          = 5

COMMS = ["Corn", "Oats", "KC_HRW_Wheat", "Rough_Rice",
         "Feeder_Cattle", "Soybeans", "Soybean_Meal", "Soybean_Oil"]

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# HMM configuration
HMM_N_STATES = 2
HMM_N_ITER   = 50
HMM_COV_TYPE = "diag"

# =====================================================================
# 2. LOAD HYPERPARAMETERS
# =====================================================================
params_path = os.path.join(OUT_DIR, "lstm_optuna_best_params.json")
if os.path.exists(params_path):
    with open(params_path, "r") as f:
        best = json.load(f)
    print(f"Loaded Optuna-tuned params from {params_path}")
else:
    best = {
        "hidden_dim": 64,
        "num_layers": 2,
        "dropout": 0.2,
        "lr": 0.001,
        "epochs": 25,
        "seq_len": 20,
        "batch_size": 64
    }
    print("Using default hyperparameters (no Optuna params found)")

HIDDEN_DIM = best["hidden_dim"]
NUM_LAYERS = best["num_layers"]
LR         = best["lr"]
DROPOUT    = best["dropout"]
EPOCHS     = best["epochs"]
SEQ_LEN    = best["seq_len"]
BATCH_SIZE = best["batch_size"]

print(f"  hidden_dim={HIDDEN_DIM}, num_layers={NUM_LAYERS}, "
      f"dropout={DROPOUT:.3f}, lr={LR:.6f}, "
      f"epochs={EPOCHS}, seq_len={SEQ_LEN}, batch_size={BATCH_SIZE}")

# =====================================================================
# 3. LSTM MODEL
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
# 4. HELPER FUNCTIONS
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


def fit_hmm_regime_probs(returns, n_states=HMM_N_STATES):
    """
    Fit a 2-state Gaussian HMM to the return series and return
    the filtered probability of being in the high-volatility state.

    Tries hmmlearn first; falls back to a 2-component Gaussian Mixture
    on rolling volatility (sklearn-based, no compilation needed).
    """
    n = len(returns)
    ret_2d = returns.reshape(-1, 1)

    # --- Attempt 1: hmmlearn (preferred) ---
    try:
        from hmmlearn.hmm import GaussianHMM
        model = GaussianHMM(
            n_components=n_states,
            covariance_type=HMM_COV_TYPE,
            n_iter=HMM_N_ITER,
            random_state=SEED,
            verbose=False
        )
        model.fit(ret_2d)
        posteriors = model.predict_proba(ret_2d)
        variances = np.array([model.covars_[i].flatten()[0]
                              for i in range(n_states)])
        high_vol_state = int(np.argmax(variances))
        probs = posteriors[:, high_vol_state]
        return np.clip(probs, 0.01, 0.99)
    except (ImportError, Exception):
        pass

    # --- Attempt 2: GMM on rolling volatility (sklearn) ---
    try:
        from sklearn.mixture import GaussianMixture
        # Compute rolling volatility (63-day window)
        roll_vol = pd.Series(returns).rolling(63, min_periods=20).std().bfill().values
        roll_2d = roll_vol.reshape(-1, 1)

        gmm = GaussianMixture(
            n_components=n_states,
            covariance_type='full',
            max_iter=200,
            random_state=SEED,
            n_init=5
        )
        gmm.fit(roll_2d)
        posteriors = gmm.predict_proba(roll_2d)

        # High-vol state = component with larger mean volatility
        high_vol_state = int(np.argmax(gmm.means_.flatten()))
        probs = posteriors[:, high_vol_state]
        return np.clip(probs, 0.01, 0.99)
    except Exception as e:
        print(f"  WARNING: Both HMM and GMM failed ({e}). Using uniform gating.")
        return np.full(n, 0.5)


def train_lstm_weighted(X_train, y_train, weights, hidden_dim, num_layers,
                        dropout, lr, epochs, batch_size, seed=SEED):
    """
    Train an LSTM model with per-sample loss weighting.

    For expert_low:  weights = 1 - g_t  (emphasize low-vol samples)
    For expert_high: weights = g_t      (emphasize high-vol samples)
    """
    model = LSTMModel(input_dim=1, hidden_dim=hidden_dim,
                      num_layers=num_layers, dropout=dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_t = torch.FloatTensor(X_train)
    y_t = torch.FloatTensor(y_train)
    w_t = torch.FloatTensor(weights)

    dataset = TensorDataset(X_t, y_t, w_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        drop_last=len(X_train) > batch_size)

    torch.manual_seed(seed)
    model.train()
    for epoch in range(epochs):
        for xb, yb, wb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            # Weighted MSE loss
            loss = (wb * (pred - yb) ** 2).mean()
            loss.backward()
            optimizer.step()

    return model


def predict_single(model, returns, mu, sigma, seq_len, idx):
    """Generate a single prediction at index idx."""
    if idx < seq_len:
        return np.nan
    seq = returns[idx - seq_len:idx]
    seq_norm = (seq - mu) / sigma
    x_in = torch.FloatTensor(seq_norm.reshape(1, seq_len, 1))
    model.eval()
    with torch.no_grad():
        pred_norm = model(x_in).item()
    return pred_norm * sigma + mu


def evaluate_breaks(predicted, actual, tol=TOL):
    """Match predicted/actual breaks within tolerance (same as existing code)."""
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
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    lead = float(np.mean(leads)) if leads else None

    return {"prec": prec, "rec": rec, "f1": f1, "lead": lead,
            "tp": tp, "fp": fp, "fn": fn}


# =====================================================================
# 5. LOAD DATA
# =====================================================================
print("\n" + "=" * 60)
print("LSTM MIXTURE-OF-EXPERTS WITH MARKOV GATING")
print("=" * 60)

data_path = os.path.join(DATA_DIR, "lstm_data.csv")
if not os.path.exists(data_path):
    print(f"ERROR: {data_path} not found. Run prepare_lstm_data.R first.")
    sys.exit(1)

df = pd.read_csv(data_path)
n_total = len(df)
print(f"Data loaded: {n_total} observations, {len(COMMS)} commodities")


# =====================================================================
# 6. WALK-FORWARD EVALUATION
# =====================================================================
print("\n" + "=" * 60)
print("WALK-FORWARD: LSTM-MoE (Soft Gating)")
print(f"  TRAIN_WIN={TRAIN_WIN}, REFIT_EVERY={REFIT_EVERY}")
print(f"  KAPPA={KAPPA}, TOL={TOL}, ROLLING_WIN={ROLLING_WIN}")
print("=" * 60)

results = []
t_start_all = time.time()

for ci, com in enumerate(COMMS):
    t_com_start = time.time()
    print(f"\n{'='*50}")
    print(f"[{ci+1}/{len(COMMS)}] COMMODITY: {com}")
    print(f"{'='*50}")

    ret = df[f"ret_{com}"].values.astype(np.float32)
    brk = df[f"break_{com}"].values.astype(bool)
    ret = np.nan_to_num(ret, nan=0.0)

    refit_points = list(range(TRAIN_WIN, n_total - 1, REFIT_EVERY))
    print(f"  {len(refit_points)} refit points")

    # Arrays to store walk-forward predictions
    pred_low_arr  = np.full(n_total, np.nan)
    pred_high_arr = np.full(n_total, np.nan)
    gate_arr      = np.full(n_total, np.nan)
    pred_moe_arr  = np.full(n_total, np.nan)

    for ri, fp in enumerate(refit_points):
        train_start = max(0, fp - TRAIN_WIN)
        train_end   = fp
        test_start  = fp + 1
        test_end    = min(fp + REFIT_EVERY + 1, n_total)

        if test_start >= n_total:
            break

        train_ret = ret[train_start:train_end]

        # ----------------------------------------------------------
        # A. Fit HMM on training window to get regime probabilities
        # ----------------------------------------------------------
        hmm_probs = fit_hmm_regime_probs(train_ret)
        # g_t for training: P(high-vol) aligned to training samples
        # We need g_t for the sequence targets, not the raw returns
        # Sequences: target at index seq_len, seq_len+1, ...
        # So g_t[i] corresponds to target at train_ret[seq_len + i]

        # Normalize training returns
        mu    = train_ret.mean()
        sigma = train_ret.std()
        if sigma < 1e-10:
            sigma = 1.0
        train_norm = (train_ret - mu) / sigma

        # Create sequences
        X_train, y_train = create_sequences(train_norm, SEQ_LEN)
        if len(X_train) < BATCH_SIZE:
            if ri == 0:
                print(f"  WARNING: too few training sequences ({len(X_train)})")
            continue

        # Align HMM probabilities with sequence targets
        # Sequence target index i corresponds to raw return index (SEQ_LEN + i)
        gate_train = hmm_probs[SEQ_LEN:SEQ_LEN + len(y_train)]
        if len(gate_train) < len(y_train):
            gate_train = np.pad(gate_train,
                                (0, len(y_train) - len(gate_train)),
                                constant_values=0.5)

        # ----------------------------------------------------------
        # B. Train two LSTM experts with weighted loss
        # ----------------------------------------------------------
        # Expert Low: weights = 1 - g_t
        w_low  = 1.0 - gate_train
        w_low  = w_low / (w_low.mean() + 1e-8)  # normalize so mean ~ 1

        # Expert High: weights = g_t
        w_high = gate_train.copy()
        w_high = w_high / (w_high.mean() + 1e-8)

        expert_low = train_lstm_weighted(
            X_train, y_train, w_low,
            HIDDEN_DIM, NUM_LAYERS, DROPOUT, LR, EPOCHS, BATCH_SIZE,
            seed=SEED + ri * 2
        )
        expert_high = train_lstm_weighted(
            X_train, y_train, w_high,
            HIDDEN_DIM, NUM_LAYERS, DROPOUT, LR, EPOCHS, BATCH_SIZE,
            seed=SEED + ri * 2 + 1
        )

        # ----------------------------------------------------------
        # C. Fit HMM on expanding window up to test start for gating
        #    (use all available data up to train_end to estimate
        #     regime probs, then predict forward)
        # ----------------------------------------------------------
        # For test-time gating, refit regime model on training data
        # and score the test window
        try:
            # Try hmmlearn first
            from hmmlearn.hmm import GaussianHMM as _HMM
            hmm_full = _HMM(
                n_components=HMM_N_STATES,
                covariance_type=HMM_COV_TYPE,
                n_iter=HMM_N_ITER,
                random_state=SEED, verbose=False
            )
            hmm_full.fit(train_ret.reshape(-1, 1))
            full_seq = ret[:test_end].reshape(-1, 1)
            full_probs = hmm_full.predict_proba(full_seq)
            variances = np.array([hmm_full.covars_[s].flatten()[0]
                                  for s in range(HMM_N_STATES)])
            high_vol_state = int(np.argmax(variances))
            test_gate = np.clip(
                full_probs[test_start:test_end, high_vol_state], 0.01, 0.99
            )
        except (ImportError, Exception):
            # Fallback: GMM on rolling volatility
            try:
                from sklearn.mixture import GaussianMixture
                roll_vol = pd.Series(ret[:test_end]).rolling(63, min_periods=20).std().fillna(method='bfill').values
                gmm_test = GaussianMixture(n_components=HMM_N_STATES,
                    covariance_type='full', max_iter=200, random_state=SEED, n_init=5)
                gmm_test.fit(roll_vol[:train_end].reshape(-1, 1))
                full_probs = gmm_test.predict_proba(roll_vol[:test_end].reshape(-1, 1))
                high_vol_state = int(np.argmax(gmm_test.means_.flatten()))
                test_gate = np.clip(
                    full_probs[test_start:test_end, high_vol_state], 0.01, 0.99
                )
            except Exception:
                test_gate = np.full(test_end - test_start, 0.5)

        # ----------------------------------------------------------
        # D. Generate predictions for test period
        # ----------------------------------------------------------
        expert_low.eval()
        expert_high.eval()

        with torch.no_grad():
            for j_offset, j in enumerate(range(test_start, test_end)):
                if j < SEQ_LEN:
                    continue

                seq = ret[j - SEQ_LEN:j]
                seq_norm = (seq - mu) / sigma
                x_in = torch.FloatTensor(seq_norm.reshape(1, SEQ_LEN, 1))

                p_low  = expert_low(x_in).item()  * sigma + mu
                p_high = expert_high(x_in).item() * sigma + mu

                g_t = test_gate[j_offset] if j_offset < len(test_gate) else 0.5

                pred_low_arr[j]  = p_low
                pred_high_arr[j] = p_high
                gate_arr[j]      = g_t
                pred_moe_arr[j]  = (1.0 - g_t) * p_low + g_t * p_high

        if (ri + 1) % 5 == 0 or ri == 0:
            print(f"  [{ri+1}/{len(refit_points)}] done")

    # ----------------------------------------------------------
    # E. Evaluate
    # ----------------------------------------------------------
    valid = ~np.isnan(pred_moe_arr)
    n_valid = valid.sum()
    if n_valid < 100:
        print(f"  WARNING: only {n_valid} valid predictions, skipping")
        continue

    act     = ret[valid]
    prd_moe = pred_moe_arr[valid]
    brk_v   = brk[valid]

    rmse = float(np.sqrt(np.mean((act - prd_moe) ** 2)))
    mae  = float(np.mean(np.abs(act - prd_moe)))

    # Residual-based break detection (same as lstm_optuna.py)
    roll_std = pd.Series(act).rolling(ROLLING_WIN, min_periods=10).std().values
    resid_abs = np.abs(act - prd_moe)
    pred_brk = resid_abs > KAPPA * roll_std
    pred_brk = np.nan_to_num(pred_brk, nan=False).astype(bool)

    ev = evaluate_breaks(pred_brk, brk_v)

    t_com = time.time() - t_com_start
    print(f"  RMSE={rmse:.5f}, MAE={mae:.5f} [{t_com:.0f}s]")
    print(f"  P={ev['prec']:.3f}, R={ev['rec']:.3f}, F1={ev['f1']:.3f}, "
          f"Lead={ev['lead']}")

    # Also evaluate individual experts for comparison
    valid_low  = ~np.isnan(pred_low_arr)
    valid_high = ~np.isnan(pred_high_arr)

    rmse_low = float(np.sqrt(np.mean(
        (ret[valid_low] - pred_low_arr[valid_low]) ** 2)))
    rmse_high = float(np.sqrt(np.mean(
        (ret[valid_high] - pred_high_arr[valid_high]) ** 2)))

    mean_gate = float(np.nanmean(gate_arr[valid]))

    results.append({
        "Commodity": com,
        "Model": "LSTM-MoE",
        "RMSE": round(rmse, 5),
        "MAE": round(mae, 5),
        "Precision": round(ev["prec"], 3),
        "Recall": round(ev["rec"], 3),
        "F1": round(ev["f1"], 3),
        "Lead": round(ev["lead"], 1) if ev["lead"] is not None else None,
        "TP": ev["tp"],
        "FP": ev["fp"],
        "FN": ev["fn"],
        "RMSE_ExpertLow": round(rmse_low, 5),
        "RMSE_ExpertHigh": round(rmse_high, 5),
        "MeanGate": round(mean_gate, 3)
    })


# =====================================================================
# 7. SUMMARY AND COMPARISON
# =====================================================================
t_total = time.time() - t_start_all
print(f"\n{'='*60}")
print(f"LSTM-MoE RESULTS (total time: {t_total/60:.1f} min)")
print(f"{'='*60}")

if not results:
    print("ERROR: no results produced.")
    sys.exit(1)

res_df = pd.DataFrame(results)
print(res_df[["Commodity", "RMSE", "Precision", "Recall", "F1",
              "Lead", "MeanGate"]].to_string(index=False))

avg_rmse = res_df["RMSE"].mean()
avg_f1   = res_df["F1"].mean()
avg_prec = res_df["Precision"].mean()
avg_rec  = res_df["Recall"].mean()
avg_gate = res_df["MeanGate"].mean()
print(f"\nAverage: RMSE={avg_rmse:.5f}, P={avg_prec:.3f}, "
      f"R={avg_rec:.3f}, F1={avg_f1:.3f}, MeanGate={avg_gate:.3f}")

# Compare with LSTM-Optuna baseline
optuna_path = os.path.join(OUT_DIR, "table_lstm_optuna_results.csv")
if os.path.exists(optuna_path):
    optuna_df = pd.read_csv(optuna_path)
    print(f"\n{'='*60}")
    print("COMPARISON: LSTM-MoE vs LSTM-Optuna")
    print(f"{'='*60}")

    for com in COMMS:
        b = optuna_df[optuna_df["Commodity"] == com]
        m = res_df[res_df["Commodity"] == com]
        if len(b) > 0 and len(m) > 0:
            b_rmse = b["RMSE"].values[0]
            m_rmse = m["RMSE"].values[0]
            b_f1 = b["F1"].values[0]
            m_f1 = m["F1"].values[0]
            print(f"  {com}:")
            print(f"    RMSE: {b_rmse:.5f} -> {m_rmse:.5f} "
                  f"({(m_rmse-b_rmse)/b_rmse*100:+.1f}%)")
            print(f"    F1:   {b_f1:.3f} -> {m_f1:.3f} "
                  f"({(m_f1-b_f1)/(b_f1+1e-8)*100:+.1f}%)")

    avg_b_f1 = optuna_df["F1"].mean()
    print(f"\n  Avg F1: LSTM-Optuna={avg_b_f1:.3f}, LSTM-MoE={avg_f1:.3f}")

# =====================================================================
# 8. SAVE RESULTS
# =====================================================================
out_path = os.path.join(OUT_DIR, "table_lstm_moe_results.csv")
res_df.to_csv(out_path, index=False)
print(f"\nSaved results to {out_path}")

# Also save a compact summary
summary = {
    "model": "LSTM-MoE",
    "hyperparams": best,
    "hmm": {"n_states": HMM_N_STATES, "n_iter": HMM_N_ITER,
            "cov_type": HMM_COV_TYPE},
    "walk_forward": {"train_win": TRAIN_WIN, "refit_every": REFIT_EVERY},
    "detection": {"kappa": KAPPA, "rolling_win": ROLLING_WIN, "tol": TOL},
    "avg_metrics": {
        "RMSE": round(avg_rmse, 5),
        "Precision": round(avg_prec, 3),
        "Recall": round(avg_rec, 3),
        "F1": round(avg_f1, 3),
        "MeanGate": round(avg_gate, 3)
    },
    "runtime_minutes": round(t_total / 60, 1),
    "n_commodities": len(results)
}
summary_path = os.path.join(OUT_DIR, "lstm_moe_summary.json")
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"Saved summary to {summary_path}")

print("\nDone.")
