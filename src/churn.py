"""Churn prediction (F-04): boosted trees + logistic-regression baseline, explainability."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import CHURN_FEATURES


def precision_at_k(y_true, p, frac: float = 0.2) -> float:
    y_true, p = np.asarray(y_true), np.asarray(p)
    k = max(1, int(len(p) * frac))
    top = np.argsort(-p)[:k]
    return float(y_true[top].mean())


def make_boosted_model(seed: int = 42):
    try:
        from xgboost import XGBClassifier

        return "xgboost", XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.9, eval_metric="auc", random_state=seed,
        )
    except ImportError:
        return "hist_gradient_boosting", HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=250, random_state=seed
        )


def train_churn(ds: pd.DataFrame, seed: int = 42) -> dict:
    X, y = ds[CHURN_FEATURES], ds["churned"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)

    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    name, model = make_boosted_model(seed)
    model.fit(Xtr, ytr)

    def evaluate(m):
        p = m.predict_proba(Xte)[:, 1]
        thr = np.sort(p)[::-1][max(1, int(len(p) * 0.2)) - 1]
        return {
            "auc_roc": float(roc_auc_score(yte, p)),
            "precision_at_top20": precision_at_k(yte, p, 0.2),
            "lift_at_top20": precision_at_k(yte, p, 0.2) / float(np.mean(yte)),
            "f1_at_top20_flagged": float(f1_score(yte, (p >= thr).astype(int))),
        }

    importance_source = "shap"
    try:
        import shap

        sv = shap.TreeExplainer(model).shap_values(Xte)
        sv = sv[1] if isinstance(sv, list) else sv
        imp = np.abs(sv).mean(axis=0)
    except Exception:
        importance_source = "permutation"
        imp = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=seed).importances_mean
    importance = pd.DataFrame({"feature": CHURN_FEATURES, "importance": imp}).sort_values("importance", ascending=False)

    return {
        "model": model,
        "model_name": name,
        "metrics": {"baseline_logreg": evaluate(base), name: evaluate(model), "n_train": int(len(Xtr)),
                    "n_test": int(len(Xte)), "churn_rate": float(y.mean()), "importance_method": importance_source},
        "importance": importance.reset_index(drop=True),
    }


def score_customers(model, feats: pd.DataFrame) -> pd.DataFrame:
    out = feats[["customer_id"]].copy()
    out["churn_probability"] = model.predict_proba(feats[CHURN_FEATURES])[:, 1]
    out["risk_band"] = pd.cut(out["churn_probability"], [-0.01, 0.3, 0.6, 1.01], labels=["Low", "Medium", "High"]).astype(str)
    return out
