"""End-to-end batch pipeline: generate -> clean -> features -> models -> artifacts.

Run:  python -m src.pipeline
Outputs go to data/processed/ (read by the Streamlit app), models/ and reports/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import churn as churn_mod
from . import drift as drift_mod
from . import forecasting as fc
from . import tracking
from .data_gen import generate_dataset
from .etl import clean_transactions, run_quality_checks
from .features import CHURN_FEATURES, build_churn_dataset, build_rfm, customer_features, daily_matrix
from .inventory import compute_policy
from .segmentation import segment_customers, segment_profile

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, MODELS = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "models"
HORIZON = 30


def _lib_available(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def run(seed: int = 42, n_customers: int = 4000, verbose: bool = True) -> dict:
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)
    for d in (RAW, PROC, MODELS):
        d.mkdir(parents=True, exist_ok=True)

    # 1. ingest + clean ---------------------------------------------------------------
    log("[1/6] Generating and cleaning data ...")
    gen = generate_dataset(seed=seed, n_customers=n_customers)
    gen["transactions"].to_csv(RAW / "transactions_raw.csv", index=False)
    tx, dq_report = clean_transactions(gen["transactions"])
    checks = run_quality_checks(tx)
    checks.to_csv(PROC / "data_quality_checks.csv", index=False)
    end = tx["order_date"].max()

    # 2. segmentation ---------------------------------------------------------------
    log("[2/6] Customer segmentation ...")
    rfm = build_rfm(tx, end + pd.Timedelta(days=1))
    seg, seg_info = segment_customers(rfm, seed=seed)
    seg.to_csv(PROC / "rfm_segments.csv", index=False)
    profile = segment_profile(seg)
    profile.to_csv(PROC / "segment_profile.csv", index=False)

    # 3. demand forecasting ------------------------------------------------------------
    log("[3/6] Demand forecasting (total + per product) ...")
    units = daily_matrix(tx, "quantity")
    revenue = daily_matrix(tx, "revenue").sum(axis=1)
    total_units = units.sum(axis=1)

    actual, preds, last_window_metrics = fc.backtest(total_units, HORIZON)
    total_metrics = fc.rolling_backtest(total_units, HORIZON)
    bt = pd.DataFrame({"date": actual.index, "actual": actual.values, **preds})
    bt.to_csv(PROC / "backtest_total.csv", index=False)
    resid_sigma = float(np.std(actual.values - preds["ensemble"]))
    total_fc = fc.forecast(total_units, HORIZON, sigma=resid_sigma)

    rev_fc = fc.forecast(revenue, HORIZON)
    total_fc["forecast_revenue"] = rev_fc["forecast"].values

    prod_fc, prod_rows, abs_err, act_sum = [], [], {m: 0.0 for m in ("seasonal_naive", "ensemble")}, 0.0
    for pid in units.columns:
        y = units[pid]
        a, p, m = fc.backtest(y, HORIZON)
        prod_rows.append({"product_id": pid, **{f"{k}_wape": v["wape"] for k, v in m.items()}})
        for k in abs_err:
            abs_err[k] += float(np.abs(a.values - p[k]).sum())
        act_sum += float(a.values.sum())
        f = fc.forecast(y, HORIZON, sigma=float(np.std(a.values - p["ensemble"])))
        f.insert(0, "product_id", pid)
        prod_fc.append(f)
    prod_fc = pd.concat(prod_fc, ignore_index=True)
    pd.concat([total_fc.assign(product_id="ALL"), prod_fc], ignore_index=True).to_csv(PROC / "forecasts.csv", index=False)
    pd.DataFrame(prod_rows).to_csv(PROC / "forecast_product_metrics.csv", index=False)
    units.sum(axis=1).rename("units").to_frame().assign(revenue=revenue).rename_axis("date").to_csv(PROC / "daily_total.csv")
    units.rename_axis("date").to_csv(PROC / "daily_units_by_product.csv")

    # 4. churn -------------------------------------------------------------------------
    log("[4/6] Churn prediction ...")
    cutoff = end - pd.Timedelta(days=90)
    ds = build_churn_dataset(tx, cutoff, horizon=90)
    res = churn_mod.train_churn(ds, seed=seed)
    joblib.dump({"model": res["model"], "features": CHURN_FEATURES}, MODELS / "churn_model.joblib", compress=3)
    res["importance"].to_csv(PROC / "churn_importance.csv", index=False)
    current = customer_features(tx, end)
    current = current[current["recency_days"] <= 180].reset_index(drop=True)
    scores = churn_mod.score_customers(res["model"], current).merge(
        seg[["customer_id", "segment", "frequency", "monetary", "recency"]], on="customer_id", how="left")
    scores.sort_values("churn_probability", ascending=False).to_csv(PROC / "churn_scores.csv", index=False)
    ds.to_csv(PROC / "churn_features_reference.csv", index=False)
    current.to_csv(PROC / "churn_features_current.csv", index=False)

    # 5. inventory ---------------------------------------------------------------------
    log("[5/6] Inventory optimisation ...")
    f30 = prod_fc.groupby("product_id")["forecast"].sum().rename("forecast_30d")
    sd = units.iloc[-90:].std().rename("hist_std_daily")
    inv_inputs = gen["products"].merge(f30, on="product_id").merge(sd, on="product_id")
    inv_inputs.to_csv(PROC / "inventory_inputs.csv", index=False)
    policy = compute_policy(inv_inputs)
    policy.to_csv(PROC / "inventory_policy.csv", index=False)

    # 6. drift baseline + metrics ----------------------------------------------------------
    log("[6/6] Drift baseline and metrics ...")
    base_drift = drift_mod.drift_report(ds, current)
    base_drift.to_csv(PROC / "drift_baseline.csv", index=False)

    metrics = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "seed": seed,
        "libraries": {k: _lib_available(k) for k in ("prophet", "xgboost", "shap", "mlflow")},
        "data": {
            "date_start": str(tx["order_date"].min().date()), "date_end": str(end.date()),
            "customers": int(tx["customer_id"].nunique()), "orders": int(tx["order_id"].nunique()),
            "products": int(tx["product_id"].nunique()), "total_revenue": float(tx["revenue"].sum()),
            "cleaning": dq_report, "quality_checks_passed": int(checks["passed"].sum()), "quality_checks_total": int(len(checks)),
        },
        "segmentation": seg_info,
        "forecast_total_units_30d_rolling": total_metrics,
        "forecast_total_units_30d_last_window": last_window_metrics,
        "forecast_products_30d_holdout": {
            "portfolio_wape_ensemble": 100 * abs_err["ensemble"] / act_sum,
            "portfolio_wape_seasonal_naive": 100 * abs_err["seasonal_naive"] / act_sum,
        },
        "churn": res["metrics"],
        "inventory": {
            "reorder_now": int((policy["status"] == "Reorder now").sum()),
            "reorder_soon": int((policy["status"] == "Reorder soon").sum()),
            "overstock": int((policy["status"] == "Overstock").sum()),
            "stockout_risk": int(policy["stockout_before_restock"].sum()),
        },
        "drift_baseline": {"features_drifted": int((base_drift["status"] == "Drift").sum()),
                           "retrain_recommended": bool(drift_mod.needs_retraining(base_drift))},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (PROC / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    tracking.log_run("retailpulse", "batch_pipeline", {"seed": seed, "n_customers": n_customers, "horizon": HORIZON},
                     {"ens_mape_total": total_metrics["ensemble"]["mape"], "ens_weekly_mape": total_metrics["ensemble"]["weekly_mape"], "churn_auc": res["metrics"][res["model_name"]]["auc_roc"],
                      "silhouette": seg_info["silhouette"]}, [PROC / "metrics.json"])
    log(f"Done in {metrics['runtime_seconds']}s -> {PROC}")
    return metrics


if __name__ == "__main__":
    run()
