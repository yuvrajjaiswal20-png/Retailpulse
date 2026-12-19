"""Drift-triggered retraining.  Usage:  python -m src.retrain [--simulate-drift 0.8] [--force]"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import pandas as pd

from . import drift, pipeline


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate-drift", type=float, default=0.0, help="severity 0..1 applied to current data")
    ap.add_argument("--force", action="store_true", help="retrain regardless of drift")
    args = ap.parse_args(argv)

    ref = pd.read_csv(pipeline.PROC / "churn_features_reference.csv")
    cur = pd.read_csv(pipeline.PROC / "churn_features_current.csv")
    if args.simulate_drift > 0:
        cur = drift.simulate_drift(cur, args.simulate_drift)
    report = drift.drift_report(ref, cur)
    trigger = args.force or drift.needs_retraining(report)

    entry = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features_drifted": int((report["status"] == "Drift").sum()),
        "max_psi": round(float(report["psi"].max()), 3),
        "simulated_severity": args.simulate_drift,
        "retrained": bool(trigger),
    }
    print(report.head(5).round(3).to_string(index=False))
    print(f"\nRetrain decision: {'YES' if trigger else 'no'} ({entry['features_drifted']} features drifted)")
    if trigger:
        pipeline.run()
    (pipeline.ROOT / "reports").mkdir(exist_ok=True)
    with open(pipeline.ROOT / "reports" / "retrain_log.jsonl", "a") as fh:
        fh.write(json.dumps(entry) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
