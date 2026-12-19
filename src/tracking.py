"""Optional MLflow experiment tracking - silently skipped if MLflow is not installed."""
from __future__ import annotations

from pathlib import Path


def log_run(experiment: str, run_name: str, params: dict, metrics: dict, artifacts: list[Path] | None = None) -> bool:
    try:
        import mlflow
    except ImportError:
        return False
    try:
        mlflow.set_tracking_uri(f"file:{Path(__file__).resolve().parents[1] / 'mlruns'}")
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v == v})
            for a in artifacts or []:
                if Path(a).exists():
                    mlflow.log_artifact(str(a))
        return True
    except Exception as exc:  # tracking must never break the pipeline
        print(f"[mlflow] skipped: {exc}")
        return False
