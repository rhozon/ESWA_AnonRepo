"""
cross_domain_energy.py — Cross-Domain Validation on Energy Commodities

Validates the regime-aware anomaly detection framework (developed for
8 agricultural commodities) on 3 energy futures: WTI Crude Oil (CL=F),
Natural Gas (NG=F), and Brent Crude (BZ=F).

Implements the same walk-forward protocol as the agricultural pipeline:
  - TRAIN_WIN = 504 days, REFIT_EVERY = 126 days
  - Composite anomaly indicator (threshold spikes + PELT changepoints)
  - 2-state HMM for regime probabilities
  - XGBoost baseline with residual-based detection (kappa=2.5)
  - MoE-Soft with HMM gating (soft-weighted experts)

Output: output/table_cross_domain_energy.csv
        Console summary comparing energy vs agricultural averages

Dependencies: yfinance, xgboost, numpy, pandas, sklearn
  (hmmlearn and ruptures are implemented inline to avoid extra installs)

Usage: python cross_domain_energy.py
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import xgboost as xgb
from sklearn.metrics import mean_squared_error
from scipy.stats import norm

warnings.filterwarnings("ignore")
np.random.seed(42)

# =====================================================================
# 1. CONFIGURATION (matches agricultural pipeline exactly)
# =====================================================================
BASE_DIR = os.path.join(
    os.environ.get("USERPROFILE", ""),
    "OneDrive - Grupo Marista", "Doutorado",
    "Artigo - Early Warnings for food security",
    "commodity_regime_project"
)
ESWA_OUT = os.path.join(BASE_DIR, "ESWA_submission", "output")
OUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(ESWA_OUT, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_WIN = 504          # 2 years
REFIT_EVERY = 126        # 6 months
ROLLING_WIN = 63         # ~3 months
SPIKE_THRESH = 2.5       # sigma threshold for spikes
N_LAGS = 5               # lag features for XGBoost
KAPPA = 2.5              # residual detection threshold
TOL = 5                  # +/- 5 day tolerance for break matching
XGB_NROUNDS = 200        # baseline rounds
XGB_NROUNDS_HIGH = 150   # high-vol expert rounds

ENERGY_TICKERS = {
    "WTI_Crude": "CL=F",
    "Natural_Gas": "NG=F",
    "Brent_Crude": "BZ=F",
}

START_DATE = "2010-01-01"
END_DATE = "2026-02-28"

# Agricultural averages from paper (Table 2 / MoE results, kappa=2.5)
AG_AVERAGES = {
    "XGB-Base": {"RMSE": 0.01755, "F1": 0.725},
    "MoE-Soft":  {"RMSE": 0.01653, "F1": 0.710},
}


# =====================================================================
# 2. DATA DOWNLOAD
# =====================================================================
def download_energy_data():
    """Download daily prices for 3 energy commodities via yfinance."""
    print("=" * 60)
    print("DOWNLOADING ENERGY COMMODITY DATA")
    print("=" * 60)

    all_data = {}
    for name, ticker in ENERGY_TICKERS.items():
        print(f"  Downloading {name} ({ticker})...", end=" ")
        try:
            df = yf.download(ticker, start=START_DATE, end=END_DATE,
                             progress=False, auto_adjust=True)
            if df.empty:
                print("EMPTY -- skipping")
                continue
            # Handle MultiIndex columns from yfinance
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            prices = df["Close"].dropna()
            print(f"{len(prices)} observations")
            all_data[name] = prices
        except Exception as e:
            print(f"ERROR: {e}")
            continue

    return all_data


# =====================================================================
# 3. PELT CHANGEPOINT DETECTION (pure numpy, no ruptures dependency)
#    Implements PELT on variance with BIC penalty, analogous to
#    R's changepoint::cpt.var(method="PELT", penalty="SIC")
# =====================================================================
def _segment_cost_var(data, start, end):
    """Negative log-likelihood cost for a segment under Gaussian model
    with known mean=0 (variance changepoint)."""
    seg = data[start:end]
    n = len(seg)
    if n < 2:
        return 0.0
    var = np.var(seg, ddof=0)
    if var < 1e-20:
        var = 1e-20
    return n * np.log(var)


def pelt_changepoints(data, min_size=21, pen=None):
    """PELT algorithm for variance changepoints (BIC penalty).
    Returns list of changepoint indices (0-based)."""
    n = len(data)
    if pen is None:
        pen = np.log(n)

    # Pre-compute cumulative sums for fast segment variance
    data_sq = data ** 2
    cum_sq = np.concatenate([[0.0], np.cumsum(data_sq)])
    cum_n = np.arange(n + 1, dtype=float)

    def seg_cost(s, e):
        seg_n = e - s
        if seg_n < 2:
            return 0.0
        seg_var = (cum_sq[e] - cum_sq[s]) / seg_n
        if seg_var < 1e-20:
            seg_var = 1e-20
        return seg_n * np.log(seg_var)

    # PELT with pruning
    F = np.full(n + 1, np.inf)
    F[0] = -pen
    cp = [[] for _ in range(n + 1)]
    R = [0]  # set of candidate starting points

    for t_star in range(min_size, n + 1):
        candidates = [tau for tau in R if (t_star - tau) >= min_size]
        if not candidates:
            # Extend without changepoint
            F[t_star] = seg_cost(0, t_star)
            cp[t_star] = []
            R.append(t_star - min_size + 1 if t_star >= min_size else t_star)
            continue

        best_cost = np.inf
        best_tau = 0
        for tau in candidates:
            cost = F[tau] + seg_cost(tau, t_star) + pen
            if cost < best_cost:
                best_cost = cost
                best_tau = tau

        # Also consider no changepoint from start
        cost_full = seg_cost(0, t_star)
        if cost_full < best_cost:
            best_cost = cost_full
            F[t_star] = cost_full
            cp[t_star] = []
        else:
            F[t_star] = best_cost
            cp[t_star] = cp[best_tau] + [best_tau] if best_tau > 0 else []

        # Prune: keep only candidates that could still be optimal
        R_new = []
        for tau in candidates:
            if F[tau] + seg_cost(tau, t_star) <= F[t_star]:
                R_new.append(tau)
        R_new.append(t_star)
        R = R_new

    return cp[n]


# =====================================================================
# 4. 2-STATE GAUSSIAN HMM (pure numpy, no hmmlearn dependency)
#    EM algorithm (Baum-Welch) for Gaussian emissions
# =====================================================================
class SimpleGaussianHMM:
    """Minimal 2-state Gaussian HMM with EM fitting."""

    def __init__(self, n_iter=100, tol=1e-4, random_state=42):
        self.n_iter = n_iter
        self.tol = tol
        self.rng = np.random.RandomState(random_state)
        self.n_states = 2
        # Parameters (set during fit)
        self.pi = None       # initial state probs
        self.A = None        # transition matrix
        self.means = None    # emission means
        self.vars = None     # emission variances

    def fit(self, data):
        """Fit HMM via Baum-Welch EM on 1D data array."""
        T = len(data)
        K = self.n_states

        # Initialize with K-means-like split
        sorted_idx = np.argsort(data)
        half = T // 2
        self.means = np.array([data[sorted_idx[:half]].mean(),
                               data[sorted_idx[half:]].mean()])
        self.vars = np.array([data[sorted_idx[:half]].var() + 1e-10,
                              data[sorted_idx[half:]].var() + 1e-10])
        self.pi = np.array([0.5, 0.5])
        self.A = np.array([[0.95, 0.05], [0.05, 0.95]])

        prev_ll = -np.inf
        for iteration in range(self.n_iter):
            # E-step: forward-backward
            log_emit = self._log_emission(data)
            alpha, log_scale = self._forward(log_emit)
            beta = self._backward(log_emit, log_scale)
            gamma = alpha * beta
            gamma = gamma / (gamma.sum(axis=1, keepdims=True) + 1e-300)

            # Xi (transition posteriors)
            xi = np.zeros((T - 1, K, K))
            for t in range(T - 1):
                for i in range(K):
                    for j in range(K):
                        xi[t, i, j] = (alpha[t, i] * self.A[i, j] *
                                        np.exp(log_emit[t + 1, j]) *
                                        beta[t + 1, j])
                s = xi[t].sum()
                if s > 0:
                    xi[t] /= s

            # M-step
            self.pi = gamma[0] / (gamma[0].sum() + 1e-300)
            for j in range(K):
                denom = gamma[:, j].sum() + 1e-300
                self.means[j] = (gamma[:, j] * data).sum() / denom
                diff = data - self.means[j]
                self.vars[j] = (gamma[:, j] * diff ** 2).sum() / denom
                self.vars[j] = max(self.vars[j], 1e-10)

                # Transition updates
                xi_sum = xi[:, j, :].sum(axis=0) + 1e-300
                self.A[j] = xi_sum / xi_sum.sum()

            # Check convergence
            ll = log_scale.sum()
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

    def predict_proba(self, data):
        """Return posterior state probabilities gamma[t, k]."""
        log_emit = self._log_emission(data)
        alpha, log_scale = self._forward(log_emit)
        beta = self._backward(log_emit, log_scale)
        gamma = alpha * beta
        gamma = gamma / (gamma.sum(axis=1, keepdims=True) + 1e-300)
        return gamma

    def _log_emission(self, data):
        """Log emission probabilities under Gaussian."""
        T = len(data)
        K = self.n_states
        log_emit = np.zeros((T, K))
        for j in range(K):
            log_emit[:, j] = (-0.5 * np.log(2 * np.pi * self.vars[j])
                              - 0.5 * (data - self.means[j]) ** 2 / self.vars[j])
        return log_emit

    def _forward(self, log_emit):
        """Scaled forward algorithm. Returns alpha and log scaling factors."""
        T, K = log_emit.shape
        alpha = np.zeros((T, K))
        log_scale = np.zeros(T)

        alpha[0] = self.pi * np.exp(log_emit[0])
        s = alpha[0].sum()
        if s > 0:
            log_scale[0] = np.log(s)
            alpha[0] /= s
        else:
            log_scale[0] = -700
            alpha[0] = 1.0 / K

        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.A) * np.exp(log_emit[t])
            s = alpha[t].sum()
            if s > 0:
                log_scale[t] = np.log(s)
                alpha[t] /= s
            else:
                log_scale[t] = -700
                alpha[t] = 1.0 / K

        return alpha, log_scale

    def _backward(self, log_emit, log_scale):
        """Scaled backward algorithm."""
        T, K = log_emit.shape
        beta = np.zeros((T, K))
        beta[T - 1] = 1.0

        for t in range(T - 2, -1, -1):
            for j in range(K):
                beta[t, j] = np.sum(
                    self.A[j] * np.exp(log_emit[t + 1]) * beta[t + 1])
            s = np.exp(log_scale[t + 1]) if log_scale[t + 1] > -500 else 1e-300
            if s > 0:
                beta[t] /= s

        return beta


# =====================================================================
# 5. COMPOSITE ANOMALY INDICATOR
# =====================================================================
def compute_composite_anomalies(returns, log_prices):
    """
    Composite anomaly indicator matching the paper:
      1. Threshold spikes: |r_t - mean(r, W)| > 2.5 * std(r, W)
      2. PELT changepoint detection on variance
    Union of both = composite anomaly.
    """
    n = len(returns)
    anomaly = np.zeros(n, dtype=bool)

    # --- Component 1: Threshold spikes ---
    roll_mean = pd.Series(returns).rolling(ROLLING_WIN, min_periods=10).mean().values
    roll_std = pd.Series(returns).rolling(ROLLING_WIN, min_periods=10).std().values

    for i in range(n):
        if not np.isnan(roll_mean[i]) and not np.isnan(roll_std[i]):
            if roll_std[i] > 1e-10:
                if abs(returns[i] - roll_mean[i]) > SPIKE_THRESH * roll_std[i]:
                    anomaly[i] = True

    # --- Component 2: PELT changepoints on variance ---
    try:
        clean_ret = np.nan_to_num(returns, nan=0.0)
        change_points = pelt_changepoints(clean_ret, min_size=21,
                                           pen=np.log(n))
        for cp in change_points:
            lo = max(0, cp - TOL)
            hi = min(n, cp + TOL + 1)
            anomaly[lo:hi] = True
    except Exception:
        pass  # If PELT fails, rely on threshold spikes only

    return anomaly


# =====================================================================
# 6. HMM REGIME PROBABILITIES
# =====================================================================
def fit_hmm_probs(returns):
    """Fit 2-state Gaussian HMM, return P(high-volatility state)."""
    n = len(returns)
    probs = np.full(n, 0.5)

    clean = np.nan_to_num(returns, nan=0.0)

    try:
        model = SimpleGaussianHMM(n_iter=100, random_state=42)
        model.fit(clean)
        posteriors = model.predict_proba(clean)

        # Identify high-vol state by comparing state variances
        hv_state = int(np.argmax(model.vars))
        probs = posteriors[:, hv_state]
    except Exception:
        pass

    return probs


# =====================================================================
# 7. FEATURE CONSTRUCTION
# =====================================================================
def build_lag_matrix(returns, n_lags=N_LAGS):
    """Build matrix of lagged returns (same as R's build_lag_matrix)."""
    n = len(returns)
    X = np.full((n, n_lags), np.nan)
    for lag in range(1, n_lags + 1):
        X[lag:, lag - 1] = returns[:-lag]
    return X


# =====================================================================
# 8. BREAK EVALUATION (matches R evaluate_breaks exactly)
# =====================================================================
def evaluate_breaks(predicted, actual, tol=TOL):
    """Match predicted/actual breaks within +/- tol days."""
    actual_idx = np.where(actual)[0]
    pred_idx = np.where(predicted)[0]

    if len(actual_idx) == 0 or len(pred_idx) == 0:
        return {"prec": 0.0, "rec": 0.0, "f1": 0.0, "lead": None,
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
            leads.append(-int(np.min(diffs[within])))

    tp = int(matched_a.sum())
    fn = int((~matched_a).sum())
    fp = int((~matched_p).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    lead = float(np.mean(leads)) if leads else None

    return {"prec": prec, "rec": rec, "f1": f1, "lead": lead,
            "tp": tp, "fp": fp, "fn": fn}


# =====================================================================
# 9. XGB-BASE WALK-FORWARD
# =====================================================================
def xgb_params_base():
    return {
        "objective": "reg:squarederror",
        "max_depth": 4,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "nthread": 1,
        "verbosity": 0,
    }


def walk_forward_xgb_base(returns, anomalies):
    """Walk-forward XGBoost baseline with residual detection (kappa=2.5)."""
    n = len(returns)
    X_lags = build_lag_matrix(returns)
    predictions = np.full(n, np.nan)
    params = xgb_params_base()

    refit_points = list(range(TRAIN_WIN, n - 1, REFIT_EVERY))

    for ri, fp in enumerate(refit_points):
        train_start = max(0, fp - TRAIN_WIN)
        train_end = fp
        test_start = fp + 1
        test_end = min(fp + REFIT_EVERY + 1, n)

        if test_start >= n:
            break

        X_tr = X_lags[train_start:train_end]
        y_tr = returns[train_start:train_end]

        # Remove rows with NaN
        valid = ~(np.isnan(X_tr).any(axis=1) | np.isnan(y_tr))
        if valid.sum() < 50:
            continue

        dtrain = xgb.DMatrix(X_tr[valid], label=y_tr[valid])
        model = xgb.train(params, dtrain, num_boost_round=XGB_NROUNDS)

        for j in range(test_start, test_end):
            if np.isnan(X_lags[j]).any():
                continue
            dtest = xgb.DMatrix(X_lags[j:j + 1])
            predictions[j] = model.predict(dtest)[0]

        if (ri + 1) % 5 == 0 or ri == 0:
            print(f"    [{ri+1}/{len(refit_points)}]", end="", flush=True)

    return predictions


# =====================================================================
# 10. MOE-SOFT WALK-FORWARD
# =====================================================================
def walk_forward_moe_soft(returns, anomalies, hmm_probs):
    """
    Walk-forward MoE-Soft with HMM gating.
    Two XGBoost experts trained with soft weights:
      Expert_Low: weight = 1 - P(high-vol)
      Expert_High: weight = P(high-vol), more regularized
    Prediction: y_hat = (1-g_t)*pred_low + g_t*pred_high
    """
    n = len(returns)
    X_lags = build_lag_matrix(returns)
    predictions = np.full(n, np.nan)

    params_low = xgb_params_base()
    params_high = xgb_params_base()
    params_high["max_depth"] = 3
    params_high["min_child_weight"] = 5

    refit_points = list(range(TRAIN_WIN, n - 1, REFIT_EVERY))

    for ri, fp in enumerate(refit_points):
        train_start = max(0, fp - TRAIN_WIN)
        train_end = fp
        test_start = fp + 1
        test_end = min(fp + REFIT_EVERY + 1, n)

        if test_start >= n:
            break

        X_tr = X_lags[train_start:train_end]
        y_tr = returns[train_start:train_end]
        p_tr = hmm_probs[train_start:train_end]

        valid = ~(np.isnan(X_tr).any(axis=1) | np.isnan(y_tr))
        if valid.sum() < 50:
            continue

        X_v = X_tr[valid]
        y_v = y_tr[valid]
        p_v = np.clip(p_tr[valid], 0.01, 0.99)

        # Train Expert-Low (weighted by 1 - P(vol))
        d_low = xgb.DMatrix(X_v, label=y_v, weight=1.0 - p_v)
        expert_low = xgb.train(params_low, d_low, num_boost_round=XGB_NROUNDS)

        # Train Expert-High (weighted by P(vol))
        d_high = xgb.DMatrix(X_v, label=y_v, weight=p_v)
        expert_high = xgb.train(params_high, d_high,
                                num_boost_round=XGB_NROUNDS_HIGH)

        for j in range(test_start, test_end):
            if np.isnan(X_lags[j]).any():
                continue
            dtest = xgb.DMatrix(X_lags[j:j + 1])
            pred_low = expert_low.predict(dtest)[0]
            pred_high = expert_high.predict(dtest)[0]
            g_t = hmm_probs[j]
            predictions[j] = (1.0 - g_t) * pred_low + g_t * pred_high

        if (ri + 1) % 5 == 0 or ri == 0:
            print(f"    [{ri+1}/{len(refit_points)}]", end="", flush=True)

    return predictions


# =====================================================================
# 11. DETECTION FROM RESIDUALS
# =====================================================================
def detect_anomalies_residual(returns, predictions, kappa=KAPPA):
    """Residual-based anomaly detection: |r_t - pred_t| > kappa * rolling_std."""
    n = len(returns)
    valid = ~np.isnan(predictions)
    detected = np.zeros(n, dtype=bool)

    # Rolling std of actual returns (same window as paper)
    roll_std = pd.Series(returns).rolling(ROLLING_WIN, min_periods=10).std().values

    for i in range(n):
        if valid[i] and not np.isnan(roll_std[i]) and roll_std[i] > 1e-10:
            residual = abs(returns[i] - predictions[i])
            if residual > kappa * roll_std[i]:
                detected[i] = True

    return detected


# =====================================================================
# 12. MAIN PIPELINE
# =====================================================================
def main():
    print("=" * 60)
    print("CROSS-DOMAIN VALIDATION: ENERGY COMMODITIES")
    print("=" * 60)
    print(f"Protocol: TRAIN_WIN={TRAIN_WIN}, REFIT_EVERY={REFIT_EVERY}")
    print(f"Detection: kappa={KAPPA}, tol=+/-{TOL} days")
    print(f"Period: {START_DATE} to {END_DATE}")
    print()

    # --- Download data ---
    price_data = download_energy_data()
    if len(price_data) == 0:
        print("ERROR: No energy data downloaded. Check internet connection.")
        sys.exit(1)

    results = []

    for name, prices in price_data.items():
        print(f"\n{'=' * 50}")
        print(f"COMMODITY: {name} ({ENERGY_TICKERS[name]})")
        print(f"{'=' * 50}")

        # --- Prepare returns ---
        prices_arr = prices.values.astype(np.float64)
        # Remove any zero or negative prices (would cause log issues)
        prices_arr = prices_arr[prices_arr > 0]
        log_prices = np.log(prices_arr)
        returns = np.diff(log_prices)
        # Remove any remaining NaN/inf
        mask = np.isfinite(returns)
        if not mask.all():
            print(f"  WARNING: {(~mask).sum()} non-finite returns removed")
            returns = returns[mask]
            log_prices = log_prices[1:][mask]
            log_prices = np.concatenate([[log_prices[0]], log_prices])
        n = len(returns)
        print(f"  Observations: {n} daily returns")

        # --- Composite anomaly indicator ---
        anomalies = compute_composite_anomalies(returns, log_prices[1:])
        n_anomalies = int(anomalies.sum())
        print(f"  Composite anomalies: {n_anomalies} ({100*n_anomalies/n:.2f}%)")

        # --- HMM regime probabilities ---
        print("  Fitting 2-state HMM...", end=" ")
        hmm_probs = fit_hmm_probs(returns)
        pct_high = 100 * (hmm_probs > 0.5).mean()
        print(f"done (high-vol {pct_high:.1f}% of days)")

        # --- Walk-forward XGB-Base ---
        print("  Walk-forward XGB-Base...", flush=True)
        preds_base = walk_forward_xgb_base(returns, anomalies)
        valid_base = ~np.isnan(preds_base)
        n_valid_base = int(valid_base.sum())
        print(f"\n    {n_valid_base} valid predictions")

        # --- Walk-forward MoE-Soft ---
        print("  Walk-forward MoE-Soft...", flush=True)
        preds_moe = walk_forward_moe_soft(returns, anomalies, hmm_probs)
        valid_moe = ~np.isnan(preds_moe)
        n_valid_moe = int(valid_moe.sum())
        print(f"\n    {n_valid_moe} valid predictions")

        # --- Evaluate XGB-Base ---
        if n_valid_base > 100:
            # Extra NaN guard on returns
            both_valid = valid_base & np.isfinite(returns)
            rmse_base = float(np.sqrt(mean_squared_error(
                returns[both_valid], preds_base[both_valid])))
            det_base = detect_anomalies_residual(returns, preds_base)
            ev_base = evaluate_breaks(
                det_base[valid_base], anomalies[valid_base])

            print(f"\n  XGB-Base:")
            print(f"    RMSE={rmse_base:.5f}")
            print(f"    P={ev_base['prec']:.3f}  R={ev_base['rec']:.3f}  "
                  f"F1={ev_base['f1']:.3f}  Lead={ev_base['lead']}")

            results.append({
                "Commodity": name,
                "Model": "XGB-Base",
                "RMSE": round(rmse_base, 5),
                "Precision": round(ev_base["prec"], 3),
                "Recall": round(ev_base["rec"], 3),
                "F1": round(ev_base["f1"], 3),
                "Lead": round(ev_base["lead"], 1) if ev_base["lead"] else None,
                "TP": ev_base["tp"],
                "FP": ev_base["fp"],
                "FN": ev_base["fn"],
                "N_Valid": n_valid_base,
                "N_Anomalies": n_anomalies,
            })
        else:
            print(f"  WARNING: XGB-Base has only {n_valid_base} valid preds")

        # --- Evaluate MoE-Soft ---
        if n_valid_moe > 100:
            both_valid_moe = valid_moe & np.isfinite(returns)
            rmse_moe = float(np.sqrt(mean_squared_error(
                returns[both_valid_moe], preds_moe[both_valid_moe])))
            det_moe = detect_anomalies_residual(returns, preds_moe)
            ev_moe = evaluate_breaks(
                det_moe[valid_moe], anomalies[valid_moe])

            print(f"\n  MoE-Soft:")
            print(f"    RMSE={rmse_moe:.5f}")
            print(f"    P={ev_moe['prec']:.3f}  R={ev_moe['rec']:.3f}  "
                  f"F1={ev_moe['f1']:.3f}  Lead={ev_moe['lead']}")

            results.append({
                "Commodity": name,
                "Model": "MoE-Soft",
                "RMSE": round(rmse_moe, 5),
                "Precision": round(ev_moe["prec"], 3),
                "Recall": round(ev_moe["rec"], 3),
                "F1": round(ev_moe["f1"], 3),
                "Lead": round(ev_moe["lead"], 1) if ev_moe["lead"] else None,
                "TP": ev_moe["tp"],
                "FP": ev_moe["fp"],
                "FN": ev_moe["fn"],
                "N_Valid": n_valid_moe,
                "N_Anomalies": n_anomalies,
            })
        else:
            print(f"  WARNING: MoE-Soft has only {n_valid_moe} valid preds")

    # =====================================================================
    # SAVE RESULTS
    # =====================================================================
    if not results:
        print("\nERROR: No results to save.")
        sys.exit(1)

    res_df = pd.DataFrame(results)

    # Save to both output locations
    out_path1 = os.path.join(OUT_DIR, "table_cross_domain_energy.csv")
    out_path2 = os.path.join(ESWA_OUT, "table_cross_domain_energy.csv")
    res_df.to_csv(out_path1, index=False)
    res_df.to_csv(out_path2, index=False)
    print(f"\nSaved to {out_path1}")
    print(f"Saved to {out_path2}")

    # =====================================================================
    # SUMMARY: ENERGY vs AGRICULTURAL AVERAGES
    # =====================================================================
    print("\n" + "=" * 60)
    print("CROSS-DOMAIN COMPARISON: ENERGY vs AGRICULTURAL")
    print("=" * 60)

    for model_name in ["XGB-Base", "MoE-Soft"]:
        subset = res_df[res_df["Model"] == model_name]
        if subset.empty:
            continue

        avg_rmse = subset["RMSE"].mean()
        avg_f1 = subset["F1"].mean()
        avg_prec = subset["Precision"].mean()
        avg_rec = subset["Recall"].mean()

        ag = AG_AVERAGES.get(model_name, {})
        ag_rmse = ag.get("RMSE", None)
        ag_f1 = ag.get("F1", None)

        print(f"\n  {model_name}:")
        print(f"    Energy avg:  RMSE={avg_rmse:.5f}  "
              f"P={avg_prec:.3f}  R={avg_rec:.3f}  F1={avg_f1:.3f}")
        if ag_rmse and ag_f1:
            rmse_ratio = avg_rmse / ag_rmse
            f1_ratio = avg_f1 / ag_f1
            print(f"    Agric. avg:  RMSE={ag_rmse:.5f}  F1={ag_f1:.3f}")
            print(f"    Ratio:       RMSE x{rmse_ratio:.2f}  F1 x{f1_ratio:.2f}")
            if f1_ratio >= 0.80:
                print(f"    --> Generalizability SUPPORTED "
                      f"(F1 ratio {f1_ratio:.0%} >= 80%)")
            else:
                print(f"    --> Generalizability PARTIAL "
                      f"(F1 ratio {f1_ratio:.0%} < 80%)")

    # Per-commodity detail table
    print("\n" + "-" * 60)
    print("PER-COMMODITY RESULTS")
    print("-" * 60)
    print(res_df.to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()
