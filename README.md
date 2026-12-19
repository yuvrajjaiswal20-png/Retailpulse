# 📊 RetailPulse — AI-Powered Customer Analytics & Demand Forecasting

End-to-end data science project for retail: **demand forecasting, customer segmentation, churn prediction and inventory optimisation**, served through an interactive Streamlit dashboard with drift monitoring and a retraining trigger.

> **Live demo:** https://retailpulse-lafdcn2kfdv9ycystwbtu5.streamlit.app/ &nbsp;|&nbsp; **Demo video:** _add link_ &nbsp;|&nbsp; **Report:** _add link_

![dashboard](reports/screenshots/overview.png)  <!-- replace with a real screenshot -->

## What it does
| ID | Feature | How it is implemented | Result (synthetic data, seed 42) |
|----|---------|----------------------|----------------------------------|
| F-01 | Ingestion & cleaning | `src/etl.py` - removes duplicates, missing customers, returns; 7 automated quality checks | 7/7 checks pass; 2,821 bad rows removed |
| F-02 | Customer segmentation | RFM scores + K-Means (k=6-8 by silhouette), DBSCAN comparison, rule-based business names | k=8, silhouette 0.35 |
| F-03 | Demand forecasting | Seasonal-naive baseline, harmonic ridge regression, optional Prophet; ensemble; 30-day horizon | MAPE 12.1% daily / 9.8% weekly (baseline 19.0%) |
| F-04 | Churn prediction | Leak-free features at a cut-off date, label = no order in next 90 days; boosted trees vs logistic baseline | AUC 0.84, lift 2.9x at top 20% |
| F-05 | Inventory optimisation | Safety stock, reorder point, EOQ, order-up-to quantity; live what-if | 1 reorder now, 1 soon, 12 overstocked |
| F-06 | Dashboard | Streamlit, 7 pages, what-if sliders, CSV export | see live demo |

**Honest reading of the numbers.** Data is *synthetic* (generated in `src/data_gen.py`), so metrics show the pipeline works, not real-world performance. Forecast MAPE is the mean over 6 rolling 30-day origins for *total* daily units. Product-level forecasts are noisier (portfolio WAPE 36.8% vs 48.1% for the baseline). Churn precision@20% is limited by a low base churn rate (14%), so lift is the more meaningful metric. Re-run `python -m src.pipeline` to regenerate everything; full numbers are in `data/processed/metrics.json`.

## Architecture
```
Raw sales / customers / inventory
        |  ETL + data-quality checks            (src/etl.py)
        v
Feature engineering: RFM, churn features, daily demand   (src/features.py)
   |-> K-Means segmentation ------------------+
   |-> Forecasting (ridge [+ Prophet]) -------+--> data/processed/*.csv --> Streamlit app (app.py)
   |-> Churn model (GBM / XGBoost) -----------+
   +-> Inventory policy (SS / ROP / EOQ) -----+
Monitoring: PSI + KS drift (src/drift.py) -> retrain trigger (src/retrain.py)
Tracking: MLflow (optional)     Packaging: Docker, Kubernetes, GitHub Actions
```
The app reads **pre-computed artifacts**, so it starts fast and runs on free hosting; the heavy modelling happens in the batch pipeline.

## Tech stack
| Category | Technology | Notes |
|---|---|---|
| Language | Python 3.11 | |
| Data / ML | pandas, NumPy, scikit-learn, SciPy | core pipeline works with only these |
| Forecasting | Harmonic ridge + **Prophet (optional)** | Prophet is auto-detected and added to the ensemble |
| Churn | scikit-learn GBM / **XGBoost (optional)** | SHAP importance if installed, else permutation |
| Dashboard | Streamlit + Plotly | |
| Tracking | **MLflow (optional)** | logs to `./mlruns` |
| Drift | PSI + KS test (own implementation), Evidently report script | |
| DevOps | Docker (multi-stage), Kubernetes manifests, GitHub Actions | |

## Quick start
```bash
git clone <your-repo-url> && cd retailpulse
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # add requirements-ml.txt for Prophet/XGBoost/SHAP/MLflow
python -m src.pipeline                                 # regenerate data, models and metrics (~5 s without Prophet)
streamlit run app.py                                   # open http://localhost:8501
pytest -q                                              # unit tests
```
Docker: `docker build -t retailpulse . && docker run -p 8501:8501 retailpulse`

### MLOps demo
```bash
mlflow ui                                              # after installing requirements-ml.txt and running the pipeline
python -m src.retrain --simulate-drift 0.8             # drift detected -> retraining triggered, logged to reports/retrain_log.jsonl
python scripts/evidently_report.py --severity 0.6      # optional HTML drift report
```

## Repository layout
```
app.py                 Streamlit dashboard
src/                   data_gen, etl, features, segmentation, forecasting, churn, inventory, drift, retrain, tracking, pipeline
tests/                 unit tests (leakage, ETL, inventory maths, drift, forecasting)
notebooks/01_eda.ipynb exploratory analysis
data/processed/        small pre-computed artifacts read by the app (committed)
models/                trained churn model (small, committed)
k8s/                   deployment, service, HPA, nightly drift-check CronJob
.github/workflows/     CI: lint, tests, pipeline smoke test, docker build
```

## Deploying the live demo (Streamlit Community Cloud, free)
1. Push this repo to GitHub (public). 2. Go to share.streamlit.io -> *New app* -> pick the repo, branch `main`, main file `app.py`. 3. Deploy and paste the URL at the top of this README. Open it in an incognito window to confirm no login is required.

## Design decisions
- **No leakage in churn:** features use only orders up to the cut-off; the label uses the following 90 days. `tests/test_core.py` checks this.
- **Forecast evaluation:** rolling-origin backtests against a seasonal-naive baseline instead of a single lucky hold-out window.
- **Graceful optional dependencies:** Prophet, XGBoost, SHAP and MLflow are used when installed and skipped otherwise, so the demo never breaks on a free tier.

## Limitations & roadmap
Not implemented yet: LSTM model, Airflow orchestration, Prometheus/Grafana monitoring, PostgreSQL/Redis, JWT/role-based access, cloud (AWS/GCP) deployment. The inventory module recommends orders but does not yet simulate stock-outs to quantify savings. Real retail data would need re-validation of every model.

## Data
All data is synthetic and generated at runtime by `src/data_gen.py`; no personal data is used.
