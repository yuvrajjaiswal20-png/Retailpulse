"""Ingestion, cleaning and data-quality checks (F-01)."""
from __future__ import annotations

import pandas as pd


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (clean dataframe, report of what was removed and why)."""
    report: dict = {"rows_raw": int(len(raw))}
    df = raw.copy()
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

    def drop(mask_keep: pd.Series, key: str) -> None:
        nonlocal df
        report[key] = int((~mask_keep).sum())
        df = df[mask_keep]

    drop(df["order_date"].notna(), "invalid_dates_removed")
    n = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = int(n - len(df))
    drop(df["customer_id"].notna(), "missing_customer_removed")
    is_return = (df["quantity"] <= 0) | df["order_id"].astype(str).str.startswith("C")
    drop(~is_return, "returns_removed")
    drop(df["unit_price"] > 0, "bad_price_removed")

    df = df.copy()
    df["revenue"] = df["quantity"] * df["unit_price"] * (1 - df["discount"])
    report["rows_clean"] = int(len(df))
    return df.reset_index(drop=True), report


def run_quality_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Lightweight expectation suite (Great-Expectations style) on the cleaned data."""
    today = pd.Timestamp.today().normalize()
    checks = [
        ("no nulls in key columns", bool(df[["order_id", "customer_id", "product_id", "order_date"]].notna().all().all())),
        ("quantity > 0", bool((df["quantity"] > 0).all())),
        ("unit_price > 0", bool((df["unit_price"] > 0).all())),
        ("discount within [0, 1]", bool(df["discount"].between(0, 1).all())),
        ("revenue >= 0", bool((df["revenue"] >= 0).all())),
        ("no future-dated orders", bool((df["order_date"] <= today).all())),
        ("no duplicate order lines", not bool(df.duplicated(["order_id", "line_no"]).any())),
    ]
    return pd.DataFrame(checks, columns=["check", "passed"])
