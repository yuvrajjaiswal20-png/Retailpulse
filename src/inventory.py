"""Inventory optimisation (F-05): safety stock, reorder point, EOQ and order recommendations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def compute_policy(
    inputs: pd.DataFrame,
    service_level: float = 0.95,
    lead_time_mult: float = 1.0,
    demand_mult: float = 1.0,
    ordering_cost: float = 500.0,
    holding_rate: float = 0.20,
    review_days: int = 7,
) -> pd.DataFrame:
    """`inputs` needs: product_id, product_name, category, unit_cost, lead_time_days, on_hand,
    on_order, forecast_30d, hist_std_daily."""
    df = inputs.copy()
    z = norm.ppf(service_level)
    d = df["forecast_30d"] / 30.0 * demand_mult
    sigma = df["hist_std_daily"] * demand_mult
    L = np.ceil(df["lead_time_days"] * lead_time_mult)

    df["avg_daily_demand"] = d
    df["safety_stock"] = np.ceil(z * sigma * np.sqrt(L))
    df["reorder_point"] = np.ceil(d * L + df["safety_stock"])
    holding = holding_rate * df["unit_cost"]
    df["eoq"] = np.ceil(np.sqrt(2 * d * 365 * ordering_cost / holding))
    position = df["on_hand"] + df["on_order"]
    df["days_of_cover"] = np.where(d > 0, df["on_hand"] / d.replace(0, np.nan), 9999.0)
    target = d * (L + review_days) + df["safety_stock"]
    needs_order = position <= df["reorder_point"]
    df["recommended_order_qty"] = np.where(needs_order, np.ceil(np.maximum(df["eoq"], target - position)), 0).astype(int)
    df["est_order_cost"] = df["recommended_order_qty"] * df["unit_cost"]
    df["stockout_before_restock"] = df["on_hand"] < d * L
    df["status"] = np.select(
        [needs_order, position <= 1.25 * df["reorder_point"], df["days_of_cover"] > 60],
        ["Reorder now", "Reorder soon", "Overstock"],
        default="Healthy",
    )
    cols = ["product_id", "product_name", "category", "status", "on_hand", "on_order", "avg_daily_demand",
            "lead_time_days", "safety_stock", "reorder_point", "eoq", "days_of_cover",
            "recommended_order_qty", "est_order_cost", "stockout_before_restock"]
    return df[cols].round(1)
