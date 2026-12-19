"""Synthetic retail data generator.

Produces three tables (transactions, customers, products) with realistic structure:
weekly + yearly seasonality, a festive-season bump, a growth trend, customers that
gradually slow down before churning, and a few deliberate data-quality problems
(duplicates, missing customer ids, returns) so the ETL step has real work to do.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = {  # category: (number of products, base price in INR)
    "Grocery": (8, 80),
    "Personal Care": (6, 220),
    "Home": (5, 450),
    "Apparel": (5, 900),
    "Electronics": (4, 2500),
    "Snacks": (6, 40),
}
CITIES = ["Ranchi", "Patna", "Kolkata", "Bengaluru", "Hyderabad", "Delhi", "Mumbai", "Pune"]
CHANNELS = ["Organic", "Paid Social", "Referral", "Email", "Walk-in"]


def make_products(rng: np.random.Generator) -> pd.DataFrame:
    rows, pid = [], 1
    for cat, (n, base_price) in CATEGORIES.items():
        for i in range(n):
            price = round(base_price * rng.uniform(0.6, 1.6), 2)
            rows.append(
                {
                    "product_id": f"P{pid:03d}",
                    "product_name": f"{cat} Item {i + 1}",
                    "category": cat,
                    "unit_price": price,
                    "unit_cost": round(price * rng.uniform(0.55, 0.8), 2),
                    "lead_time_days": int(rng.integers(3, 15)),
                    "popularity": float(rng.pareto(2.0) + 0.3),
                }
            )
            pid += 1
    return pd.DataFrame(rows)


def demand_index(dates: pd.DatetimeIndex) -> np.ndarray:
    """Relative demand per day: trend x weekday x annual cycle x festive bump."""
    t = np.arange(len(dates))
    trend = 1 + 0.0004 * t
    dow = np.array([0.9, 0.9, 0.95, 1.0, 1.1, 1.3, 1.25])[dates.dayofweek.values]
    annual = 1 + 0.15 * np.sin(2 * np.pi * (dates.dayofyear.values - 80) / 365.25)
    m, d = dates.month.values, dates.day.values
    festive = (
        1
        + 0.5 * (((m == 10) & (d >= 15)) | ((m == 11) & (d <= 15)))
        + 0.2 * ((m == 12) & (d >= 20))
    )
    return trend * dow * annual * festive


def generate_dataset(
    seed: int = 42,
    n_customers: int = 4000,
    start: str = "2023-01-01",
    end: str = "2024-12-31",
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n_days = len(dates)
    base_idx = demand_index(dates)

    products = make_products(rng)
    prob_prod = (products["popularity"] / products["popularity"].sum()).values

    existing = rng.random(n_customers) < 0.55  # customers already active when the window starts
    true_signup = np.where(existing, -rng.integers(0, 365, n_customers), rng.integers(0, int(n_days * 0.97), n_customers))
    signup_off = np.maximum(true_signup, 0)
    rate = rng.gamma(2.0, 0.6, n_customers) + 0.15  # orders per month
    churner = rng.random(n_customers) < 0.50
    churn_off = np.where(churner, true_signup + rng.integers(90, 450, n_customers), n_days + 10_000)

    cust_ids, order_dates = [], []
    for c in range(n_customers):
        s, e = int(signup_off[c]), int(min(churn_off[c], n_days))
        if e - s < 5:
            continue
        idx = np.arange(s, e)
        w = base_idx[idx].copy()
        if churner[c]:  # activity fades in the ~75 days before churning
            w *= np.clip((churn_off[c] - idx) / 75.0, 0.2, 1.0)
        k = max(1, rng.poisson(rate[c] * len(idx) / 30.0))
        chosen = rng.choice(idx, size=k, p=w / w.sum())
        cust_ids.append(np.full(k, c))
        order_dates.append(chosen)

    cust_arr = np.concatenate(cust_ids)
    date_arr = dates[np.concatenate(order_dates)]
    n_orders = len(cust_arr)
    orders = pd.DataFrame(
        {
            "order_id": "INV" + pd.Series(np.arange(n_orders)).astype(str).str.zfill(6),
            "customer_id": "C" + pd.Series(cust_arr + 1).astype(str).str.zfill(4),
            "order_date": date_arr,
            "n_items": np.clip(1 + rng.poisson(1.2, n_orders), 1, 6),
        }
    )

    lines = orders.loc[orders.index.repeat(orders["n_items"])].drop(columns="n_items").reset_index(drop=True)
    lines["line_no"] = lines.groupby("order_id").cumcount() + 1
    n_lines = len(lines)
    pidx = rng.choice(len(products), size=n_lines, p=prob_prod)
    lines["product_id"] = products["product_id"].values[pidx]
    lines["quantity"] = 1 + rng.poisson(0.8, n_lines)
    lines["unit_price"] = products["unit_price"].values[pidx]
    promo = rng.random(n_lines) < 0.10
    lines["discount"] = np.where(promo, rng.choice([0.05, 0.10, 0.20], n_lines), 0.0)

    # --- deliberate data quality problems -------------------------------------------
    dup = lines.sample(frac=0.004, random_state=seed)
    lines = pd.concat([lines, dup], ignore_index=True)
    lines.loc[lines.sample(frac=0.01, random_state=seed + 1).index, "customer_id"] = np.nan
    ret = lines.sample(frac=0.005, random_state=seed + 2).index
    lines.loc[ret, "quantity"] = -lines.loc[ret, "quantity"]
    lines.loc[ret, "order_id"] = "C" + lines.loc[ret, "order_id"].astype(str)
    lines = lines.sort_values(["order_date", "order_id", "line_no"]).reset_index(drop=True)

    customers = pd.DataFrame(
        {
            "customer_id": "C" + pd.Series(np.arange(1, n_customers + 1)).astype(str).str.zfill(4),
            "signup_date": dates[0] + pd.to_timedelta(true_signup, unit="D"),
            "city": rng.choice(CITIES, n_customers),
            "acquisition_channel": rng.choice(CHANNELS, n_customers),
        }
    )

    # --- current stock position per product ------------------------------------------
    last30 = lines[(lines["order_date"] > dates[-31]) & (lines["quantity"] > 0)]
    mean_d = last30.groupby("product_id")["quantity"].sum().reindex(products["product_id"]).fillna(1).values / 30
    products["on_hand"] = np.round(mean_d * rng.uniform(2, 75, len(products))).astype(int)
    products["on_order"] = np.where(rng.random(len(products)) < 0.2, np.round(mean_d * 10), 0).astype(int)
    return {"transactions": lines, "customers": customers, "products": products.drop(columns="popularity")}
