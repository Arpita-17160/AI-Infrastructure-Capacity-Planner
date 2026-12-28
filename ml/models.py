"""Forecasting model wrappers (Phase 6).

Every model has the same interface so they can be compared fairly:

    model.fit(X, y, dates)      X: DataFrame of driver features, y: target Series
    model.predict(X, dates)     returns numpy array

`extrapolates` says whether the model can produce sensible values OUTSIDE the
range of feature values it was trained on. This matters because a capacity
forecast is, by definition, about load the system has never seen:

  * linear / hybrid / prophet  -> follow the learned trend beyond the data
  * xgboost (trees)            -> predictions go FLAT beyond the training range
  * stacking                   -> includes xgboost as a base learner, so it is
                                   marked non-extrapolating too (see StackingModel)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)


class BaseModel:
    name = "base"
    extrapolates = True

    def fit(self, X: pd.DataFrame, y: pd.Series, dates: pd.Series | None = None):
        raise NotImplementedError

    def predict(self, X: pd.DataFrame, dates: pd.Series | None = None) -> np.ndarray:
        raise NotImplementedError


class LinearModel(BaseModel):
    """Standardised ridge regression: the simple, extrapolation-safe baseline."""

    name = "linear"
    extrapolates = True

    def __init__(self, alpha: float = 1.0):
        self.pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, X, y, dates=None):
        self.pipe.fit(X.to_numpy(), y.to_numpy())
        return self

    def predict(self, X, dates=None):
        return self.pipe.predict(X.to_numpy())


class XGBModel(BaseModel):
    """Gradient-boosted trees. Strong inside the training range, flat outside it."""

    name = "xgboost"
    extrapolates = False

    def __init__(self, seed: int = 42, n_estimators: int = 300, max_depth: int = 3):
        # imported lazily so the rest of the package (baselines, intervals, drift, linear
        # models) still works on a machine where xgboost is not installed
        from xgboost import XGBRegressor

        self.model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.05,
            subsample=0.8,
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )

    def fit(self, X, y, dates=None):
        self.model.fit(X.to_numpy(), y.to_numpy())
        return self

    def predict(self, X, dates=None):
        return self.model.predict(X.to_numpy())


class HybridModel(BaseModel):
    """Linear trend + XGBoost fitted to the linear model's residuals.

    The linear part carries the trend beyond the training range; XGBoost
    captures non-linear structure inside it.
    """

    name = "hybrid"
    extrapolates = True

    def __init__(self, seed: int = 42):
        self.linear = LinearModel()
        self.trees = XGBModel(seed=seed, n_estimators=150, max_depth=2)

    def fit(self, X, y, dates=None):
        self.linear.fit(X, y)
        residual = y.to_numpy() - self.linear.predict(X)
        self.trees.fit(X, pd.Series(residual))
        return self

    def predict(self, X, dates=None):
        return self.linear.predict(X) + self.trees.predict(X)


class ProphetModel(BaseModel):
    """Prophet time-series model with the workload drivers as regressors.

    Weekly/yearly seasonality is switched off on purpose: weekday effects are
    already carried by the traffic regressor, and forecasting one date per
    month would otherwise pick up arbitrary weekday noise.
    """

    name = "prophet"
    extrapolates = True

    def __init__(self, changepoint_prior_scale: float = 0.01):
        self.changepoint_prior_scale = changepoint_prior_scale
        self.model = None
        self.regressors: list[str] = []

    def fit(self, X, y, dates=None):
        from prophet import Prophet

        # cmdstanpy re-initialises its logger on import, so silence it here
        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
        logging.getLogger("prophet").setLevel(logging.ERROR)

        if dates is None:
            raise ValueError("ProphetModel needs dates")
        self.regressors = list(X.columns)
        frame = X.reset_index(drop=True).copy()
        frame.insert(0, "ds", pd.to_datetime(dates).reset_index(drop=True))
        frame["y"] = y.reset_index(drop=True)

        self.model = Prophet(
            growth="linear",
            weekly_seasonality=False,
            yearly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=self.changepoint_prior_scale,
        )
        for col in self.regressors:
            self.model.add_regressor(col)
        # the Stan backend configures its logger lazily on first fit
        for name in ("cmdstanpy", "prophet"):
            lg = logging.getLogger(name)
            lg.setLevel(logging.ERROR)
            lg.disabled = True
        self.model.fit(frame)
        return self

    def predict(self, X, dates=None):
        if dates is None:
            raise ValueError("ProphetModel needs dates")
        frame = X.reset_index(drop=True).copy()
        frame.insert(0, "ds", pd.to_datetime(dates).reset_index(drop=True))
        return self.model.predict(frame)["yhat"].to_numpy()


class StackingModel(BaseModel):
    """Ridge meta-model stacked over Linear, Prophet and XGBoost.

    This is an EXPERIMENT, not a replacement: it is compared against the other
    four candidates on the same chronological hold-out, and only wins a given
    resource if its validation RMSE is actually lower (see ResourceForecaster).

    How it avoids leakage (the concern with naive stacking): the meta-model is
    trained on OUT-OF-FOLD base predictions from a chronological, EXPANDING
    TimeSeriesSplit - never a shuffled K-fold, since shuffling a time series
    would let a base model train on data from after the point it is
    "predicting". Each base model only ever contributes a prediction for a
    fold it was NOT fitted on. After the meta-model is fit, the three base
    models are refit once more on ALL the training data, for use at inference.

    extrapolates = False: XGBoost is one of the three base learners and its
    predictions go flat beyond the training range, so the stack's behaviour
    out of range is not guaranteed to be sound either, even though the
    meta-model itself is linear. The forecaster's extrapolation guard
    therefore skips this model under the same condition it skips plain
    XGBoost (see ResourceForecaster._pick).
    """

    name = "stacking"
    extrapolates = False
    base_names: tuple[str, ...] = ("linear", "prophet", "xgboost")

    def __init__(self, seed: int = 42, n_splits: int = 5, meta_alpha: float = 1.0):
        self.seed = seed
        self.n_splits = n_splits
        self.meta_alpha = meta_alpha
        self.base_models: dict[str, BaseModel] = {}
        self.meta: Ridge | None = None
        self.weights_: dict[str, float] = {}   # meta-model coefficients, for inspection

    def _make_base(self, name: str) -> BaseModel:
        return MODEL_REGISTRY[name](seed=self.seed) if name in ("xgboost", "hybrid") else MODEL_REGISTRY[name]()

    def fit(self, X: pd.DataFrame, y: pd.Series, dates: pd.Series | None = None) -> "StackingModel":
        if dates is None:
            raise ValueError("StackingModel needs dates (Prophet is one of its base learners)")
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)
        dates = pd.Series(dates).reset_index(drop=True)
        n = len(X)

        # An expanding-window split: each fold trains on everything BEFORE the
        # fold and predicts the fold itself, so no base model ever sees the
        # future of what it is asked to predict.
        n_splits = min(self.n_splits, n // 20, n - 1)
        if n_splits < 2:
            raise ValueError(
                f"StackingModel needs more history to cross-validate safely (got {n} rows)"
            )
        splitter = TimeSeriesSplit(n_splits=n_splits)

        oof = {name: np.full(n, np.nan) for name in self.base_names}
        for train_idx, test_idx in splitter.split(X):
            for name in self.base_names:
                model = self._make_base(name)
                model.fit(X.iloc[train_idx], y.iloc[train_idx], dates.iloc[train_idx])
                oof[name][test_idx] = model.predict(X.iloc[test_idx], dates.iloc[test_idx])

        # Rows before the first fold's test window have no out-of-fold
        # prediction (there was no earlier data to train a fold on) and are
        # dropped from the meta-model's training set.
        covered = ~np.isnan(oof[self.base_names[0]])
        if covered.sum() < 10:
            raise ValueError("Not enough out-of-fold coverage to fit the stacking meta-model")
        meta_X = np.column_stack([oof[name][covered] for name in self.base_names])
        meta_y = y.to_numpy()[covered]

        self.meta = Ridge(alpha=self.meta_alpha)
        self.meta.fit(meta_X, meta_y)
        self.weights_ = {name: round(float(w), 4) for name, w in zip(self.base_names, self.meta.coef_)}
        self.weights_["intercept"] = round(float(self.meta.intercept_), 4)

        # Refit every base model on ALL the training data for real predictions.
        self.base_models = {
            name: self._make_base(name).fit(X, y, dates) for name in self.base_names
        }
        return self

    def predict(self, X: pd.DataFrame, dates: pd.Series | None = None) -> np.ndarray:
        if dates is None:
            raise ValueError("StackingModel needs dates (Prophet is one of its base learners)")
        if self.meta is None:
            raise RuntimeError("StackingModel.fit must be called before predict")
        base_preds = np.column_stack(
            [self.base_models[name].predict(X, dates) for name in self.base_names]
        )
        return self.meta.predict(base_preds)


class _Baseline(BaseModel):
    """Driver-free reference forecasts. A real model has to beat these to be worth having."""

    is_baseline = True
    extrapolates = True


class LastValueBaseline(_Baseline):
    """Persistence: tomorrow looks like the last value seen in training."""

    name = "baseline_last"

    def fit(self, X, y, dates=None):
        self.value_ = float(np.asarray(y)[-1])
        return self

    def predict(self, X, dates=None):
        return np.full(len(X), self.value_)


class MeanBaseline(_Baseline):
    """The training average, regardless of load."""

    name = "baseline_mean"

    def fit(self, X, y, dates=None):
        self.value_ = float(np.mean(np.asarray(y)))
        return self

    def predict(self, X, dates=None):
        return np.full(len(X), self.value_)


class TimeTrendBaseline(_Baseline):
    """A straight line through time (no users / traffic). Answers: do the drivers add anything?"""

    name = "baseline_trend"

    def fit(self, X, y, dates=None):
        if dates is None:
            raise ValueError("TimeTrendBaseline needs dates")
        t = self._days(dates)
        self.t0_ = float(t.min())
        self.slope_, self.intercept_ = np.polyfit(t - self.t0_, np.asarray(y, dtype=float), 1)
        return self

    @staticmethod
    def _days(dates) -> np.ndarray:
        return (pd.to_datetime(pd.Series(dates)).astype("datetime64[ns]").astype("int64").to_numpy()
                / 86_400e9)

    def predict(self, X, dates=None):
        if dates is None:
            raise ValueError("TimeTrendBaseline needs dates")
        return self.intercept_ + self.slope_ * (self._days(dates) - self.t0_)


BASELINE_REGISTRY = {
    "baseline_last": LastValueBaseline,
    "baseline_mean": MeanBaseline,
    "baseline_trend": TimeTrendBaseline,
}


def make_baseline(name: str) -> BaseModel:
    if name not in BASELINE_REGISTRY:
        raise ValueError(f"Unknown baseline '{name}'. Choose from {sorted(BASELINE_REGISTRY)}")
    return BASELINE_REGISTRY[name]()


MODEL_REGISTRY = {
    "linear": LinearModel,
    "xgboost": XGBModel,
    "hybrid": HybridModel,
    "prophet": ProphetModel,
    "stacking": StackingModel,
}


def make_model(name: str, seed: int = 42) -> BaseModel:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from {sorted(MODEL_REGISTRY)}")
    cls = MODEL_REGISTRY[name]
    return cls(seed=seed) if name in ("xgboost", "hybrid", "stacking") else cls()


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mape(y_true, y_pred, eps: float = 1e-9) -> float:
    y_true = np.asarray(y_true, dtype=float)
    return float(np.mean(np.abs(y_true - np.asarray(y_pred)) / np.maximum(np.abs(y_true), eps)) * 100)
