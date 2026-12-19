"""Customer segmentation: RFM + K-Means (with DBSCAN comparison) (F-02)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .features import rfm_scores

ACTIONS = {
    "Champions": "Reward with early access and loyalty perks; ask for referrals.",
    "Loyal Customers": "Upsell premium products; enrol in the loyalty programme.",
    "Potential Loyalists": "Offer membership and cross-sell to raise purchase frequency.",
    "New Customers": "Run a welcome journey and a second-purchase incentive.",
    "At Risk": "Send personalised win-back offers before they lapse.",
    "Cant Lose Them": "Priority outreach with a strong offer; high past value is slipping.",
    "Hibernating": "Low-cost reactivation campaign; otherwise reduce marketing spend.",
    "Needs Attention": "Time-limited offers and reminders based on past purchases.",
}


def name_segment(r: float, f: float, m: float) -> str:
    """Rule-based business label from the mean R/F/M quintile score (1-5) of a cluster."""
    if r >= 4 and f >= 4:
        return "Champions"
    if f >= 3.5 and r >= 3:
        return "Loyal Customers"
    if r >= 4 and f < 2.5:
        return "New Customers"
    if r >= 3 and f < 3.5:
        return "Potential Loyalists"
    if r >= 2 and f >= 3:
        return "At Risk"
    if m >= 4 and r < 2.5:
        return "Cant Lose Them"
    if r < 2.5 and f < 2.5:
        return "Hibernating"
    return "Needs Attention"


def segment_customers(rfm: pd.DataFrame, k_values=(6, 7, 8), seed: int = 42):
    scored = rfm_scores(rfm)
    X = StandardScaler().fit_transform(np.log1p(scored[["recency", "frequency", "monetary"]]))

    sil = {}
    for k in k_values:
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
        sil[k] = float(silhouette_score(X, labels, sample_size=min(2000, len(X)), random_state=seed))
    best_k = max(sil, key=sil.get)
    scored["cluster"] = KMeans(n_clusters=best_k, n_init=10, random_state=seed).fit_predict(X)

    means = scored.groupby("cluster")[["R", "F", "M"]].mean()
    names, seen = {}, {}
    for cl, row in means.iterrows():
        base = name_segment(row["R"], row["F"], row["M"])
        seen[base] = seen.get(base, 0) + 1
        names[cl] = base if seen[base] == 1 else f"{base} #{seen[base]}"
    scored["segment"] = scored["cluster"].map(names)

    db = DBSCAN(eps=0.5, min_samples=15).fit_predict(X)
    info = {
        "k_chosen": int(best_k),
        "silhouette_by_k": {str(k): v for k, v in sil.items()},
        "silhouette": sil[best_k],
        "dbscan_clusters": int(len(set(db)) - (1 if -1 in db else 0)),
        "dbscan_noise_share": float((db == -1).mean()),
    }
    return scored, info


def segment_profile(seg: pd.DataFrame) -> pd.DataFrame:
    g = seg.groupby("segment").agg(
        customers=("customer_id", "count"),
        avg_recency_days=("recency", "mean"),
        avg_orders=("frequency", "mean"),
        avg_spend=("monetary", "mean"),
        total_revenue=("monetary", "sum"),
    )
    g["customer_share_pct"] = 100 * g["customers"] / g["customers"].sum()
    g["revenue_share_pct"] = 100 * g["total_revenue"] / g["total_revenue"].sum()
    g["recommended_action"] = [ACTIONS.get(s.split(" #")[0], "") for s in g.index]
    return g.round(1).sort_values("total_revenue", ascending=False).reset_index()
