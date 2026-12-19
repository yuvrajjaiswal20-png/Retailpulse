"""Feature engineering: orders, RFM, churn features, daily demand series."""
from __future__ import annotations

import pandas as pd

CHURN_FEATURES = [
    "recency_days", "frequency", "monetary", "avg_order_value", "tenure_days",
    "mean_gap_days", "std_gap_days", "orders_last_30", "orders_last_90",
    "orders_prev_90", "order_trend", "n_products", "items_per_order", "avg_discount",
]


def orders_table(tx: pd.DataFrame) -> pd.DataFrame:
    return tx.groupby(["order_id", "customer_id", "order_date"], as_index=False).agg(
        revenue=("revenue", "sum"),
        items=("quantity", "sum"),
        discount=("discount", "mean"),
    )


def build_rfm(tx: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    orders = orders_table(tx)
    rfm = orders.groupby("customer_id").agg(
        last_order=("order_date", "max"),
        frequency=("order_id", "nunique"),
        monetary=("revenue", "sum"),
    )
    rfm["recency"] = (snapshot - rfm["last_order"]).dt.days
    return rfm.reset_index()


def customer_features(tx: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """Behavioural features using ONLY transactions up to `asof` (no leakage)."""
    tx = tx[tx["order_date"] <= asof]
    orders = orders_table(tx).sort_values(["customer_id", "order_date"])
    orders["gap"] = orders.groupby("customer_id")["order_date"].diff().dt.days
    days_ago = (asof - orders["order_date"]).dt.days
    orders["in30"] = days_ago < 30
    orders["in90"] = days_ago < 90
    orders["prev90"] = (days_ago >= 90) & (days_ago < 180)

    f = orders.groupby("customer_id").agg(
        first=("order_date", "min"),
        last=("order_date", "max"),
        frequency=("order_id", "count"),
        monetary=("revenue", "sum"),
        avg_order_value=("revenue", "mean"),
        mean_gap_days=("gap", "mean"),
        std_gap_days=("gap", "std"),
        orders_last_30=("in30", "sum"),
        orders_last_90=("in90", "sum"),
        orders_prev_90=("prev90", "sum"),
        items_per_order=("items", "mean"),
        avg_discount=("discount", "mean"),
    )
    f["recency_days"] = (asof - f["last"]).dt.days
    f["tenure_days"] = (asof - f["first"]).dt.days
    f["order_trend"] = (f["orders_last_90"] + 1) / (f["orders_prev_90"] + 1)
    f["n_products"] = tx.groupby("customer_id")["product_id"].nunique()
    f["mean_gap_days"] = f["mean_gap_days"].fillna(365.0)
    f["std_gap_days"] = f["std_gap_days"].fillna(0.0)
    return f.drop(columns=["first", "last"]).reset_index()


def build_churn_dataset(
    tx: pd.DataFrame, cutoff: pd.Timestamp, horizon: int = 90, lookback: int = 180
) -> pd.DataFrame:
    """Features at `cutoff`; label = 1 if the customer places no order in the next `horizon` days."""
    feats = customer_features(tx, cutoff)
    feats = feats[feats["recency_days"] <= lookback].copy()
    future = tx[(tx["order_date"] > cutoff) & (tx["order_date"] <= cutoff + pd.Timedelta(days=horizon))]
    returned = set(future["customer_id"].unique())
    feats["churned"] = (~feats["customer_id"].isin(returned)).astype(int)
    return feats.reset_index(drop=True)


def daily_matrix(tx: pd.DataFrame, value: str = "quantity") -> pd.DataFrame:
    """Complete daily grid (date x product) with zeros on days without sales."""
    full = pd.date_range(tx["order_date"].min(), tx["order_date"].max(), freq="D")
    m = tx.pivot_table(index="order_date", columns="product_id", values=value, aggfunc="sum", fill_value=0)
    return m.reindex(full, fill_value=0).astype(float)


def rfm_scores(rfm: pd.DataFrame) -> pd.DataFrame:
    out = rfm.copy()

    def quintile(s: pd.Series) -> pd.Series:
        return pd.qcut(s.rank(method="first"), 5, labels=False) + 1

    out["R"] = 6 - quintile(out["recency"])  # 5 = most recent
    out["F"] = quintile(out["frequency"])
    out["M"] = quintile(out["monetary"])
    return out
