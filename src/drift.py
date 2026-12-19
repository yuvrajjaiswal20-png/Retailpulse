"""Data drift detection: PSI + Kolmogorov-Smirnov, drift simulation, retrain trigger."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .features import CHURN_FEATURES

PSI_WARN, PSI_DRIFT = 0.10, 0.25


def psi(reference, current, bins: int = 10, eps: float = 1e-4) -> float:
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref) + eps
    q = np.histogram(cur, edges)[0] / len(cur) + eps
    return float(np.sum((q - p) * np.log(q / p)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, features=CHURN_FEATURES) -> pd.DataFrame:
    rows = []
    for f in features:
        v = psi(reference[f], current[f])
        ks = ks_2samp(reference[f], current[f])
        rows.append({"feature": f, "psi": v, "ks_statistic": ks.statistic, "ks_pvalue": ks.pvalue,
                     "status": "Drift" if v >= PSI_DRIFT else "Warning" if v >= PSI_WARN else "Stable"})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def needs_retraining(report: pd.DataFrame, min_drifted: int = 2) -> bool:
    return int((report["status"] == "Drift").sum()) >= min_drifted


SHIFTS = {  # relative change at severity 1.0
    "recency_days": +1.5, "frequency": -0.4, "monetary": -0.4, "avg_order_value": -0.3,
    "orders_last_30": -0.7, "orders_last_90": -0.6, "order_trend": -0.5, "mean_gap_days": +0.8,
}


def simulate_drift(df: pd.DataFrame, severity: float, seed: int = 0) -> pd.DataFrame:
    """Shift behaviour features to mimic a market change (severity 0..1)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    for col, rel in SHIFTS.items():
        out[col] = out[col] * (1 + rel * severity) * rng.normal(1, 0.02, len(out))
    return out
