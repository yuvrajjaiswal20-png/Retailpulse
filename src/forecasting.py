"""Demand forecasting (F-03): Prophet (if installed) + harmonic ridge regression, ensembled."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def mape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = y > 0
    return float(np.mean(np.abs((y[m] - yhat[m]) / y[m])) * 100) if m.any() else float("nan")


def wape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / max(y.sum(), 1e-9) * 100)


def weekly_mape(y, yhat) -> float:
    """MAPE after summing to whole weeks - how many retailers actually plan stock."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    n = (len(y) // 7) * 7
    if n == 0:
        return float("nan")
    return mape(y[:n].reshape(-1, 7).sum(1), yhat[:n].reshape(-1, 7).sum(1))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


def seasonal_naive(train: pd.Series, horizon: int) -> np.ndarray:
    """Repeat the last 7 days - the baseline every model must beat."""
    return np.resize(train.values[-7:], horizon).astype(float)


class HarmonicRidge:
    """Log-linear trend + weekly/annual Fourier terms + festive flags, fitted with Ridge."""

    def __init__(self, weekly: int = 3, yearly: int = 2, alpha: float = 1.0):
        self.weekly, self.yearly = weekly, yearly
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def _X(self, idx: pd.DatetimeIndex) -> np.ndarray:
        # trend is frozen at the end of the training window so it can never explode when extrapolated
        cols = [np.minimum((idx - self.t0).days.values, self.t_max) / 365.25]
        for k in range(1, self.weekly + 1):
            a = 2 * np.pi * k * idx.dayofweek.values / 7
            cols += [np.sin(a), np.cos(a)]
        for k in range(1, self.yearly + 1):
            a = 2 * np.pi * k * idx.dayofyear.values / 365.25
            cols += [np.sin(a), np.cos(a)]
        m, d = idx.month.values, idx.day.values
        cols.append((((m == 10) & (d >= 15)) | ((m == 11) & (d <= 15))).astype(float))
        cols.append(((m == 12) & (d >= 20)).astype(float))
        return np.column_stack(cols)

    def fit(self, idx: pd.DatetimeIndex, y) -> "HarmonicRidge":
        self.t0 = idx[0]
        self.t_max = (idx[-1] - idx[0]).days
        self.model.fit(self._X(idx), np.log1p(np.asarray(y, float)))
        return self

    def predict(self, idx: pd.DatetimeIndex) -> np.ndarray:
        return np.clip(np.expm1(self.model.predict(self._X(idx))), 0, None)


def prophet_forecast(train_idx, y, future_idx):
    """Return Prophet predictions, or None if Prophet is not installed."""
    try:
        from prophet import Prophet
    except ImportError:
        return None
    m = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False,
                seasonality_mode="multiplicative")
    m.fit(pd.DataFrame({"ds": train_idx, "y": np.asarray(y, float)}))
    return np.clip(m.predict(pd.DataFrame({"ds": future_idx}))["yhat"].values, 0, None)


def _model_predictions(train: pd.Series, future_idx: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    preds = {"seasonal_naive": seasonal_naive(train, len(future_idx))}
    preds["harmonic_ridge"] = HarmonicRidge().fit(train.index, train.values).predict(future_idx)
    p = prophet_forecast(train.index, train.values, future_idx)
    if p is not None:
        preds["prophet"] = p
    preds["ensemble"] = np.mean([v for k, v in preds.items() if k != "seasonal_naive"], axis=0)
    return preds


def backtest(y: pd.Series, horizon: int = 30):
    """Hold out the last `horizon` days; return (actual, predictions per model, metrics per model)."""
    train, test = y.iloc[:-horizon], y.iloc[-horizon:]
    preds = _model_predictions(train, test.index)
    metrics = {
        k: {"mape": mape(test.values, v), "weekly_mape": weekly_mape(test.values, v), "wape": wape(test.values, v), "rmse": rmse(test.values, v)}
        for k, v in preds.items()
    }
    return test, preds, metrics


def rolling_backtest(y: pd.Series, horizon: int = 30, n_origins: int = 6, step: int = 30) -> dict:
    """Average metrics over several forecast origins (more reliable than one hold-out window)."""
    runs = [backtest(y.iloc[: len(y) - i * step], horizon)[2] for i in range(n_origins)]
    return {
        model: {m: float(np.nanmean([r[model][m] for r in runs])) for m in runs[0][model]}
        for model in runs[0]
    } | {"n_origins": n_origins}


def forecast(y: pd.Series, horizon: int = 30, sigma: float | None = None) -> pd.DataFrame:
    """Fit on all history and forecast `horizon` days ahead with an ~80% interval."""
    future = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    yhat = _model_predictions(y, future)["ensemble"]
    if sigma is None:
        sigma = float(np.std(y.values[-90:] - np.mean(y.values[-90:])) * 0.5)
    return pd.DataFrame(
        {
            "date": future,
            "forecast": yhat,
            "lower": np.clip(yhat - 1.28 * sigma, 0, None),
            "upper": yhat + 1.28 * sigma,
        }
    )
