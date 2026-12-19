"""Optional: HTML data-drift report with Evidently AI (pip install evidently==0.4.40).

    python scripts/evidently_report.py --severity 0.6
Writes reports/drift_report.html - screenshot it for the project report / demo video.
"""
import argparse
from pathlib import Path

import pandas as pd

from src import drift
from src.features import CHURN_FEATURES

ap = argparse.ArgumentParser()
ap.add_argument("--severity", type=float, default=0.6)
args = ap.parse_args()

from evidently.metric_preset import DataDriftPreset  # noqa: E402
from evidently.report import Report  # noqa: E402

root = Path(__file__).resolve().parents[1]
ref = pd.read_csv(root / "data/processed/churn_features_reference.csv")[CHURN_FEATURES]
cur = drift.simulate_drift(pd.read_csv(root / "data/processed/churn_features_current.csv"), args.severity)[CHURN_FEATURES]
report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=ref, current_data=cur)
out = root / "reports" / "drift_report.html"
report.save_html(str(out))
print("saved", out)
