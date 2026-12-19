"""Unit tests. Run with:  pytest -q"""
import numpy as np
import pandas as pd

from src import drift, forecasting as fc
from src.data_gen import generate_dataset
from src.etl import clean_transactions, run_quality_checks
from src.features import build_rfm, customer_features
from src.inventory import compute_policy
from src.segmentation import segment_customers

_CACHE = {}


def data():
    if not _CACHE:
        raw = generate_dataset(seed=7, n_customers=500)["transactions"]
        tx, rep = clean_transactions(raw)
        _CACHE.update(raw=raw, tx=tx, rep=rep)
    return _CACHE


def test_etl_removes_problem_rows_and_passes_checks():
    d = data()
    assert d["rep"]["duplicates_removed"] > 0
    assert d["rep"]["missing_customer_removed"] > 0
    assert d["rep"]["returns_removed"] > 0
    assert run_quality_checks(d["tx"])["passed"].all()


def test_churn_features_have_no_future_leakage():
    tx = data()["tx"]
    asof = tx["order_date"].max() - pd.Timedelta(days=120)
    a = customer_features(tx, asof)
    b = customer_features(tx[tx["order_date"] <= asof], asof)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_segmentation_returns_6_to_8_named_segments():
    tx = data()["tx"]
    rfm = build_rfm(tx, tx["order_date"].max() + pd.Timedelta(days=1))
    seg, info = segment_customers(rfm)
    assert 6 <= info["k_chosen"] <= 8
    assert seg["segment"].notna().all() and seg["segment"].nunique() == info["k_chosen"]


def test_metrics_basic():
    assert fc.mape([100, 200], [110, 180]) == 10.0
    assert fc.wape([100, 100], [90, 110]) == 10.0
    assert fc.weekly_mape(np.ones(14) * 10, np.ones(14) * 11) == 10.0


def test_forecast_is_finite_and_non_negative():
    daily = data()["tx"].groupby("order_date")["quantity"].sum()
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()), fill_value=0)
    out = fc.forecast(daily, 30)
    assert len(out) == 30 and np.isfinite(out["forecast"]).all() and (out["forecast"] >= 0).all()
    assert (out["lower"] <= out["upper"]).all()


def test_inventory_formulas():
    inp = pd.DataFrame([{"product_id": "P1", "product_name": "x", "category": "c", "unit_cost": 10.0,
                         "lead_time_days": 4, "on_hand": 5, "on_order": 0, "forecast_30d": 300.0, "hist_std_daily": 3.0}])
    out = compute_policy(inp, service_level=0.95, ordering_cost=100, holding_rate=0.2).iloc[0]
    assert out["safety_stock"] == np.ceil(1.6449 * 3.0 * 2)  # z * sigma * sqrt(L)
    assert out["reorder_point"] == np.ceil(10 * 4 + out["safety_stock"])  # d*L + SS
    assert out["status"] == "Reorder now" and out["recommended_order_qty"] > 0


def test_psi_detects_shift_and_ignores_identical():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 5000)
    assert drift.psi(x, x.copy()) < 0.01
    assert drift.psi(x, x + 1.5) > 0.25


def test_simulated_drift_triggers_retraining():
    tx = data()["tx"]
    end = tx["order_date"].max()
    ref = customer_features(tx, end - pd.Timedelta(days=90))
    cur = customer_features(tx, end)
    assert not drift.needs_retraining(drift.drift_report(cur, cur))
    assert drift.needs_retraining(drift.drift_report(ref, drift.simulate_drift(cur, 1.0)))
