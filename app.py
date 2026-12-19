"""RetailPulse dashboard (F-06).  Run:  streamlit run app.py"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import drift as drift_mod
from src.inventory import compute_policy

PROC = Path(__file__).parent / "data" / "processed"
st.set_page_config(page_title="RetailPulse", page_icon="📊", layout="wide")


@st.cache_data(show_spinner="Preparing demo data ...")
def load() -> dict:
    if not (PROC / "metrics.json").exists():  # first run on a fresh clone
        from src import pipeline

        pipeline.run(verbose=False)
    rd = lambda n, **kw: pd.read_csv(PROC / n, **kw)  # noqa: E731
    return {
        "metrics": json.loads((PROC / "metrics.json").read_text()),
        "daily": rd("daily_total.csv", parse_dates=["date"]),
        "by_product": rd("daily_units_by_product.csv", parse_dates=["date"]).set_index("date"),
        "forecasts": rd("forecasts.csv", parse_dates=["date"]),
        "backtest": rd("backtest_total.csv", parse_dates=["date"]),
        "seg": rd("rfm_segments.csv"),
        "profile": rd("segment_profile.csv"),
        "scores": rd("churn_scores.csv"),
        "importance": rd("churn_importance.csv"),
        "inv_inputs": rd("inventory_inputs.csv"),
        "ref": rd("churn_features_reference.csv"),
        "cur": rd("churn_features_current.csv"),
        "quality": rd("data_quality_checks.csv"),
    }


D = load()
M = D["metrics"]
inr = lambda x: f"₹{x:,.0f}"  # noqa: E731

st.sidebar.title("📊 RetailPulse")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Demand Forecast", "Customer Segments", "Churn Risk", "Inventory", "Monitoring & Drift", "About"],
)
st.sidebar.caption("Demo uses a synthetic retail dataset (2023-2024). No login needed.")


def download(df: pd.DataFrame, name: str, label: str = "⬇️ Download CSV") -> None:
    st.download_button(label, df.to_csv(index=False).encode(), file_name=name, mime="text/csv")


# --------------------------------------------------------------------------- Overview
if page == "Overview":
    st.title("RetailPulse — Customer Analytics & Demand Forecasting")
    st.caption("Segmentation • Demand forecasting • Churn prediction • Inventory optimisation • Drift monitoring")
    roll = M["forecast_total_units_30d_rolling"]["ensemble"]
    churn_m = M["churn"][[k for k in M["churn"] if isinstance(M["churn"][k], dict) and k != "baseline_logreg"][0]]
    c = st.columns(5)
    c[0].metric("Revenue (clean data)", inr(M["data"]["total_revenue"]))
    c[1].metric("Customers", f'{M["data"]["customers"]:,}')
    c[2].metric("Forecast MAPE (30d, daily)", f'{roll["mape"]:.1f}%', help="Average over 6 rolling forecast origins")
    c[3].metric("Churn AUC-ROC", f'{churn_m["auc_roc"]:.2f}')
    c[4].metric("Segments", M["segmentation"]["k_chosen"])

    d = D["daily"].copy()
    d["units_7d_avg"] = d["units"].rolling(7).mean()
    fc = D["forecasts"].query("product_id == 'ALL'")
    fig = go.Figure()
    fig.add_scatter(x=d["date"], y=d["units"], name="Daily units", line=dict(width=1), opacity=0.45)
    fig.add_scatter(x=d["date"], y=d["units_7d_avg"], name="7-day average")
    fig.add_scatter(x=fc["date"], y=fc["forecast"], name="30-day forecast", line=dict(dash="dash", width=3))
    fig.update_layout(title="Total demand (units) with 30-day forecast", height=420, margin=dict(t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("How to use this demo")
    st.markdown(
        "1. **Demand Forecast** – pick a product and try the what-if sliders.\n"
        "2. **Customer Segments / Churn Risk** – see who to reward and who to win back.\n"
        "3. **Inventory** – change service level or lead time and watch reorder recommendations update.\n"
        "4. **Monitoring & Drift** – drag the drift slider to simulate a market change and see the retrain alert."
    )

# --------------------------------------------------------------------------- Forecast
elif page == "Demand Forecast":
    st.title("Demand Forecast")
    prods = D["inv_inputs"].set_index("product_id")["product_name"].to_dict()
    choice = st.selectbox("Product", ["ALL"] + list(prods), format_func=lambda p: "All products" if p == "ALL" else f"{p} · {prods[p]}")
    hist = D["daily"].set_index("date")["units"] if choice == "ALL" else D["by_product"][choice]
    fc = D["forecasts"].query("product_id == @choice").copy()

    c1, c2, c3 = st.columns(3)
    uplift = c1.slider("What-if: promotion / demand uplift (%)", -50, 100, 0, 5)
    window = c2.slider("History shown (days)", 30, 365, 120, 30)
    show_ci = c3.checkbox("Show 80% interval", True)
    k = 1 + uplift / 100
    fc["whatif"] = fc["forecast"] * k

    fig = go.Figure()
    h = hist.iloc[-window:]
    fig.add_scatter(x=h.index, y=h.values, name="History")
    if show_ci:
        fig.add_scatter(x=fc["date"], y=fc["upper"] * k, line=dict(width=0), showlegend=False)
        fig.add_scatter(x=fc["date"], y=fc["lower"] * k, fill="tonexty", line=dict(width=0), name="80% interval")
    fig.add_scatter(x=fc["date"], y=fc["forecast"], name="Baseline forecast", line=dict(dash="dash"))
    if uplift:
        fig.add_scatter(x=fc["date"], y=fc["whatif"], name=f"What-if ({uplift:+d}%)", line=dict(width=3))
    fig.update_layout(height=430, yaxis_title="Units / day", margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)

    a, b = st.columns(2)
    a.metric("Next 30 days (baseline)", f'{fc["forecast"].sum():,.0f} units')
    b.metric("Next 30 days (what-if)", f'{fc["whatif"].sum():,.0f} units', f'{fc["whatif"].sum() - fc["forecast"].sum():+,.0f}')

    st.subheader("Model accuracy")
    roll = M["forecast_total_units_30d_rolling"]
    tbl = pd.DataFrame({m: v for m, v in roll.items() if isinstance(v, dict)}).T.rename(
        columns={"mape": "MAPE %", "weekly_mape": "Weekly MAPE %", "wape": "WAPE %", "rmse": "RMSE"}).round(1)
    st.caption(f"Total daily demand, averaged over {roll['n_origins']} rolling 30-day forecast origins. Seasonal-naive is the baseline.")
    st.dataframe(tbl, use_container_width=True)
    st.caption(f"Product level is noisier: portfolio WAPE {M['forecast_products_30d_holdout']['portfolio_wape_ensemble']:.0f}% "
               f"vs {M['forecast_products_30d_holdout']['portfolio_wape_seasonal_naive']:.0f}% for the naive baseline.")
    bt = D["backtest"]
    fig2 = go.Figure()
    fig2.add_scatter(x=bt["date"], y=bt["actual"], name="Actual")
    fig2.add_scatter(x=bt["date"], y=bt["ensemble"], name="Ensemble forecast")
    fig2.update_layout(title="Last 30-day hold-out: actual vs forecast", height=320, margin=dict(t=50))
    st.plotly_chart(fig2, use_container_width=True)
    download(fc[["date", "forecast", "lower", "upper", "whatif"]], f"forecast_{choice}.csv")

# --------------------------------------------------------------------------- Segments
elif page == "Customer Segments":
    st.title("Customer Segments (RFM + K-Means)")
    s = M["segmentation"]
    st.caption(f"K-Means with k={s['k_chosen']} chosen by silhouette ({s['silhouette']:.2f}); DBSCAN comparison found "
               f"{s['dbscan_clusters']} dense cluster(s) and {s['dbscan_noise_share']:.0%} noise, so K-Means is used.")
    prof = D["profile"]
    a, b = st.columns(2)
    a.plotly_chart(px.bar(prof, x="segment", y="customers", color="segment", title="Customers per segment").update_layout(showlegend=False, height=380), use_container_width=True)
    b.plotly_chart(px.bar(prof, x="segment", y="revenue_share_pct", color="segment", title="Revenue share (%)").update_layout(showlegend=False, height=380), use_container_width=True)
    sample = D["seg"].sample(min(1500, len(D["seg"])), random_state=1)
    st.plotly_chart(px.scatter(sample, x="frequency", y="monetary", color="segment", log_y=True, opacity=0.6,
                               title="Frequency vs spend (log scale)").update_layout(height=420), use_container_width=True)
    st.subheader("Segment playbook")
    st.dataframe(prof, use_container_width=True, hide_index=True)
    download(D["seg"][["customer_id", "recency", "frequency", "monetary", "segment"]], "customer_segments.csv")

# --------------------------------------------------------------------------- Churn
elif page == "Churn Risk":
    st.title("Churn Risk")
    ch = M["churn"]
    best = [k for k in ch if isinstance(ch[k], dict) and k != "baseline_logreg"][0]
    m1, m2 = ch[best], ch["baseline_logreg"]
    c = st.columns(4)
    c[0].metric(f"AUC-ROC ({best})", f'{m1["auc_roc"]:.2f}', f'{m1["auc_roc"] - m2["auc_roc"]:+.2f} vs logistic')
    c[1].metric("Precision @ top 20%", f'{m1["precision_at_top20"]:.2f}')
    c[2].metric("Lift @ top 20%", f'{m1["lift_at_top20"]:.1f}×')
    c[3].metric("Base churn rate", f'{ch["churn_rate"]:.0%}')
    st.caption("Churn = no purchase in the 90 days after the cut-off date. Features use only data before the cut-off (no leakage).")

    sc = D["scores"]
    f1, f2 = st.columns(2)
    bands = f1.multiselect("Risk band", ["High", "Medium", "Low"], default=["High"])
    segs = f2.multiselect("Segment", sorted(sc["segment"].dropna().unique()))
    view = sc[sc["risk_band"].isin(bands)]
    if segs:
        view = view[view["segment"].isin(segs)]
    a, b = st.columns([1, 1])
    a.plotly_chart(px.histogram(sc, x="churn_probability", color="risk_band", nbins=40, title="Distribution of churn probability",
                                category_orders={"risk_band": ["Low", "Medium", "High"]}).update_layout(height=360), use_container_width=True)
    imp = D["importance"].head(10).iloc[::-1]
    b.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h",
                          title=f"Top drivers ({ch['importance_method']} importance)").update_layout(height=360), use_container_width=True)
    st.subheader(f"{len(view):,} customers match")
    st.dataframe(view.head(500).round(3), use_container_width=True, hide_index=True)
    download(view, "churn_risk_customers.csv")

# --------------------------------------------------------------------------- Inventory
elif page == "Inventory":
    st.title("Inventory Optimisation")
    c = st.columns(4)
    sl = c[0].slider("Service level", 0.80, 0.99, 0.95, 0.01)
    lt = c[1].slider("Lead-time multiplier", 0.5, 2.0, 1.0, 0.1)
    dm = c[2].slider("Demand multiplier", 0.5, 2.0, 1.0, 0.1)
    oc = c[3].number_input("Ordering cost per order (₹)", 100, 5000, 500, 100)
    pol = compute_policy(D["inv_inputs"], sl, lt, dm, float(oc))
    k = st.columns(4)
    k[0].metric("Reorder now", int((pol["status"] == "Reorder now").sum()))
    k[1].metric("Reorder soon", int((pol["status"] == "Reorder soon").sum()))
    k[2].metric("Overstock", int((pol["status"] == "Overstock").sum()))
    k[3].metric("Purchase order value", inr(pol["est_order_cost"].sum()))
    st.plotly_chart(px.bar(pol.sort_values("days_of_cover").head(20), x="product_id", y="days_of_cover", color="status",
                           title="Days of cover (20 lowest)").update_layout(height=380), use_container_width=True)
    only = st.checkbox("Show only products needing action", True)
    view = pol[pol["status"].isin(["Reorder now", "Reorder soon", "Overstock"])] if only else pol
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.caption("Safety stock = z·σ·√L, reorder point = demand·L + safety stock, order quantity = max(EOQ, order-up-to level − position).")
    download(pol, "inventory_recommendations.csv")

# --------------------------------------------------------------------------- Monitoring
elif page == "Monitoring & Drift":
    st.title("Monitoring & Drift")
    st.write("Reference = features the churn model was trained on. Current = latest customer snapshot. "
             "Move the slider to simulate a market change (e.g. customers buying less often).")
    sev = st.slider("Simulated drift severity", 0.0, 1.0, 0.0, 0.05)
    cur = drift_mod.simulate_drift(D["cur"], sev) if sev > 0 else D["cur"]
    rep = drift_mod.drift_report(D["ref"], cur)
    drifted = int((rep["status"] == "Drift").sum())
    c = st.columns(3)
    c[0].metric("Features drifted (PSI ≥ 0.25)", drifted)
    c[1].metric("Warnings (PSI ≥ 0.10)", int((rep["status"] == "Warning").sum()))
    c[2].metric("Retrain recommended", "YES" if drift_mod.needs_retraining(rep) else "No")
    if drift_mod.needs_retraining(rep):
        st.error("Drift threshold exceeded - the retraining job (`python -m src.retrain`) would be triggered.")
    else:
        st.success("Model inputs look stable.")
    colors = {"Stable": "#2e8b57", "Warning": "#e6a700", "Drift": "#c0392b"}
    st.plotly_chart(px.bar(rep, x="psi", y="feature", color="status", color_discrete_map=colors, orientation="h",
                           title="Population Stability Index per feature").update_layout(height=480, yaxis=dict(autorange="reversed")), use_container_width=True)
    st.dataframe(rep.round(4), use_container_width=True, hide_index=True)
    st.subheader("Data-quality checks (ETL)")
    st.dataframe(D["quality"], use_container_width=True, hide_index=True)
    st.caption(f"Rows removed during cleaning: {M['data']['cleaning']}")

# --------------------------------------------------------------------------- About
else:
    st.title("About RetailPulse")
    st.code(
        "Raw sales / customers / inventory\n"
        "        │  ETL + data-quality checks\n"
        "        ▼\n"
        " Feature engineering (RFM, churn features, daily demand)\n"
        "   ├─► K-Means segmentation ─────────┐\n"
        "   ├─► Forecasting (Prophet + ridge) ├─► data/processed/*.csv ─► Streamlit dashboard\n"
        "   ├─► Churn model (XGBoost/GBM) ────┤\n"
        "   └─► Inventory policy (SS/ROP/EOQ) ┘\n"
        "MLflow tracking • PSI/KS drift monitor • retrain trigger • Docker • Kubernetes • GitHub Actions",
        language="text",
    )
    st.json({"libraries_used_in_last_run": M["libraries"], "last_run": M["generated_at"], "runtime_seconds": M["runtime_seconds"]})
    st.caption("All data is synthetic and generated by src/data_gen.py.")
