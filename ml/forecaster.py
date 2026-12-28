"""Resource forecaster (Phase 6).

Learns how resource usage responds to users and traffic, then forecasts the
next N months from a workload prediction (ml/workload.py).

    workload (users, effective_rps)  ->  CPU, RAM, network, storage, cost

Design decisions worth knowing:

* Models are trained on DAILY PEAKS (see ml/preprocessing.py) because capacity
  planning cares about peaks, not averages.
* Storage is learned as a daily GROWTH RATE and accumulated from today's
  level. A level can't be extrapolated safely; a rate that scales with users can.
* Cost is learned from users + predicted storage + predicted network.
* Every candidate model is evaluated on a chronological hold-out (never
  shuffled). The winner is chosen by validation RMSE, not hard-coded.
* A model that cannot extrapolate (XGBoost) is skipped automatically when the
  forecast leaves the range it was trained on.
* Forecasts are demand estimates and are NOT clipped: CPU of 180% means
  "needs 1.8x today's CPU", which is exactly what capacity planning must see.
* Phase 2: every model is also scored against driver-free baselines (last value, mean, time
  trend), the hold-out predictions are kept (actual vs predicted), and split-conformal
  prediction intervals are calibrated from the hold-out errors (see ml/uncertainty.py).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from config import load_config, resolve_path
from ml.models import BASELINE_REGISTRY, BaseModel, make_baseline, make_model, mae, mape, rmse
from ml.preprocessing import build_daily_dataset, chronological_split
from ml.uncertainty import DEFAULT_LEVELS, IntervalCalibration

DAYS_PER_MONTH = 30.4375

# target -> driver features (column names in the daily training table)
TARGET_SPECS: dict[str, list[str]] = {
    "cpu_peak_percent": ["avg_rps"],
    "ram_peak_gb": ["users", "avg_rps"],
    "network_peak_mbps": ["avg_rps"],
    "storage_delta_gb": ["users"],
    "cost_usd": ["users", "storage_gb", "network_peak_mbps"],
}

EXTRAPOLATION_TOLERANCE = 1.05   # feature may exceed training max by 5% before we call it extrapolation


@dataclass
class ResourceForecaster:
    candidate_models: list[str]
    validation_fraction: float = 0.30
    seed: int = 42
    stacking_folds: int = 5
    interval_coverage: float = 0.9            # the interval reported in forecast() output
    extrapolation_widening: float = 1.0       # see ml/uncertainty.py

    metrics_: Optional[pd.DataFrame] = None
    ranking_: dict[str, list[str]] = field(default_factory=dict)
    models_: dict[str, dict[str, BaseModel]] = field(default_factory=dict)
    baselines_: Optional[pd.DataFrame] = None             # hold-out scores of the naive baselines
    validation_predictions_: Optional[pd.DataFrame] = None  # hold-out actual vs predicted
    calibration_: Optional[IntervalCalibration] = None
    feature_ranges_: dict[str, tuple[float, float]] = field(default_factory=dict)
    current_state_: dict[str, float] = field(default_factory=dict)
    last_date_: Optional[pd.Timestamp] = None
    fitted_: bool = False

    # ------------------------------------------------------------ training
    def _fit_one(self, name: str, X: pd.DataFrame, y: pd.Series, dates: pd.Series) -> BaseModel:
        model = make_model(name, seed=self.seed)
        if name == "stacking":
            model.n_splits = self.stacking_folds
        return model.fit(X, y, dates)

    def evaluate(self, daily: pd.DataFrame) -> pd.DataFrame:
        """Train on the early part, score on the later part. Returns a metrics table."""
        train, valid = chronological_split(daily, self.validation_fraction)
        rows, preds, base_rows = [], [], []
        for target, features in TARGET_SPECS.items():
            for bname in BASELINE_REGISTRY:
                base = make_baseline(bname).fit(train[features], train[target], train["date"])
                bpred = base.predict(valid[features], valid["date"])
                base_rows.append(dict(target=target, model=bname, mae=mae(valid[target], bpred),
                                      rmse=rmse(valid[target], bpred), mape=mape(valid[target], bpred)))
                preds.append(self._pred_frame(target, bname, "baseline", valid, bpred))
            for name in self.candidate_models:
                started = time.perf_counter()
                try:
                    model = self._fit_one(name, train[features], train[target], train["date"])
                    pred = model.predict(valid[features], valid["date"])
                    preds.append(self._pred_frame(target, name, "model", valid, pred))
                    rows.append(
                        dict(
                            target=target, model=name,
                            mae=mae(valid[target], pred),
                            rmse=rmse(valid[target], pred),
                            mape=mape(valid[target], pred),
                            extrapolates=model.extrapolates,
                            seconds=round(time.perf_counter() - started, 2),
                            error="",
                        )
                    )
                except Exception as exc:  # a failing model must not kill the run
                    rows.append(dict(target=target, model=name, mae=np.nan, rmse=np.nan,
                                     mape=np.nan, extrapolates=False, seconds=0.0,
                                     error=f"{type(exc).__name__}: {exc}"))
        self.baselines_ = pd.DataFrame(base_rows)
        self.validation_predictions_ = pd.concat(preds, ignore_index=True)
        return pd.DataFrame(rows)

    @staticmethod
    def _pred_frame(target: str, name: str, kind: str, valid: pd.DataFrame, pred) -> pd.DataFrame:
        return pd.DataFrame({"date": valid["date"].to_numpy(), "target": target, "model": name,
                             "kind": kind, "actual": valid[target].to_numpy(),
                             "predicted": np.asarray(pred, dtype=float)})

    def fit(self, daily: pd.DataFrame) -> "ResourceForecaster":
        """Evaluate all candidates, rank them, then refit every one on ALL the data."""
        self.metrics_ = self.evaluate(daily)

        self.ranking_ = {}
        for target in TARGET_SPECS:
            ok = self.metrics_[(self.metrics_["target"] == target) & self.metrics_["rmse"].notna()]
            self.ranking_[target] = list(ok.sort_values("rmse")["model"])
            if not self.ranking_[target]:
                raise RuntimeError(f"No candidate model could be trained for '{target}'")

        self.calibration_ = IntervalCalibration.from_validation(
            self.validation_predictions_, levels=DEFAULT_LEVELS, primary=self.interval_coverage,
            extrapolation_widening=self.extrapolation_widening)

        self.models_ = {t: {} for t in TARGET_SPECS}
        for target, features in TARGET_SPECS.items():
            for name in self.ranking_[target]:
                self.models_[target][name] = self._fit_one(
                    name, daily[features], daily[target], daily["date"]
                )

        all_features = {f for fs in TARGET_SPECS.values() for f in fs}
        self.feature_ranges_ = {f: (float(daily[f].min()), float(daily[f].max())) for f in all_features}

        last30 = daily.tail(30)
        self.current_state_ = {
            "users": float(last30["users"].mean()),
            "avg_rps": float(last30["avg_rps"].mean()),
            "cpu_peak_percent": float(last30["cpu_peak_percent"].mean()),
            "ram_peak_gb": float(last30["ram_peak_gb"].mean()),
            "network_peak_mbps": float(last30["network_peak_mbps"].mean()),
            "storage_gb": float(daily["storage_gb"].iloc[-1]),
            "cost_usd": float(last30["cost_usd"].mean()),
        }
        self.last_date_ = pd.Timestamp(daily["date"].iloc[-1])
        self.fitted_ = True
        return self

    # ---------------------------------------------------------- forecasting
    def _pick(self, target: str, X: pd.DataFrame, notes: list[str]) -> tuple[str, BaseModel]:
        """Best-ranked model that is safe for the feature range being forecast."""
        out_of_range = any(
            X[f].max() > self.feature_ranges_[f][1] * EXTRAPOLATION_TOLERANCE
            for f in TARGET_SPECS[target]
        )
        for name in self.ranking_[target]:
            model = self.models_[target][name]
            if out_of_range and not model.extrapolates:
                notes.append(
                    f"{target}: '{name}' skipped - forecast is beyond the training range "
                    f"and this model is not marked safe to extrapolate"
                )
                continue
            return name, model
        raise RuntimeError(f"No extrapolation-safe model available for '{target}'")

    def forecast(
        self,
        workload: pd.DataFrame,
        current_users: Optional[float] = None,
        current_storage_gb: Optional[float] = None,
    ) -> pd.DataFrame:
        """Forecast resources for each month of a workload prediction.

        Returns columns: month, users, cpu_peak_percent, ram_peak_gb,
        storage_gb, network_peak_mbps, cost_usd.
        `df.attrs["models_used"]` and `df.attrs["notes"]` explain the choices.
        """
        if not self.fitted_:
            raise RuntimeError("Forecaster is not fitted")
        if not {"month", "users", "effective_rps"} <= set(workload.columns):
            raise ValueError("workload must contain month, users and effective_rps columns")

        w = workload.sort_values("month").reset_index(drop=True)
        users0 = self.current_state_["users"] if current_users is None else float(current_users)
        storage0 = self.current_state_["storage_gb"] if current_storage_gb is None else float(current_storage_gb)

        notes: list[str] = []
        used: dict[str, str] = {}
        dates = pd.Series(
            [self.last_date_ + pd.Timedelta(days=round(m * DAYS_PER_MONTH)) for m in w["month"]]
        )
        base = pd.DataFrame({"users": w["users"].astype(float), "avg_rps": w["effective_rps"].astype(float)})

        def predict(target: str, X: pd.DataFrame) -> np.ndarray:
            name, model = self._pick(target, X, notes)
            used[target] = name
            return model.predict(X[TARGET_SPECS[target]], dates)

        cpu = predict("cpu_peak_percent", base)
        ram = predict("ram_peak_gb", base)
        net = predict("network_peak_mbps", base)

        # storage: learn the daily growth RATE from users, then accumulate
        users_prev = np.concatenate([[users0], base["users"].to_numpy()[:-1]])
        users_avg = (users_prev + base["users"].to_numpy()) / 2
        rate_X = pd.DataFrame({"users": users_avg, "avg_rps": base["avg_rps"]})
        rate = predict("storage_delta_gb", rate_X)
        rate = np.maximum(rate, 0.0)                       # storage never shrinks on its own
        storage = storage0 + np.cumsum(rate * DAYS_PER_MONTH)

        cost_X = pd.DataFrame({"users": base["users"], "avg_rps": base["avg_rps"],
                               "storage_gb": storage, "network_peak_mbps": net})
        cost = predict("cost_usd", cost_X)

        out = pd.DataFrame(
            {
                "month": w["month"],
                "users": w["users"],
                "cpu_peak_percent": np.round(cpu, 1),
                "ram_peak_gb": np.round(ram, 2),
                "storage_gb": np.round(storage, 1),
                "network_peak_mbps": np.round(net, 0),
                "cost_usd": np.round(cost, 0),
            }
        )
        out.attrs["models_used"] = used
        self._add_intervals(out, used, notes, base, rate_X, cost_X, rate, storage0)
        out.attrs["notes"] = sorted(set(notes))
        return out

    # ----------------------------------------------------------- intervals
    def half_width(self, target: str, model: str, X: pd.DataFrame,
                   coverage: Optional[float] = None) -> np.ndarray:
        """Per-row interval half-width (same unit as the target), widened beyond the training range."""
        cal = self.calibration_
        ratio = np.ones(len(X))
        for f in TARGET_SPECS[target]:
            top = self.feature_ranges_[f][1]
            if top > 0:
                ratio = np.maximum(ratio, X[f].to_numpy(dtype=float) / top)
        return cal.half_width(target, model, coverage) * cal.widening(ratio)

    def _add_intervals(self, out, used, notes, base, rate_X, cost_X, rate, storage0) -> None:
        """Append <col>_lower / <col>_upper (coverage = self.interval_coverage) to the forecast."""
        cal = self.calibration_
        if cal is None:
            notes.append("prediction intervals unavailable: this model file predates Phase 2 - retrain "
                         "(python -m ml.train)")
            return
        specs = {   # column -> (target, X, decimals)
            "cpu_peak_percent": ("cpu_peak_percent", base, 1),
            "ram_peak_gb": ("ram_peak_gb", base, 2),
            "network_peak_mbps": ("network_peak_mbps", base, 0),
            "cost_usd": ("cost_usd", cost_X, 0),
        }
        missing = []
        for col, (target, X, nd) in specs.items():
            name = used[target]
            if not cal.has(target, name):
                missing.append(col)
                continue
            hw = self.half_width(target, name, X)
            out[f"{col}_lower"] = np.round(np.maximum(out[col].to_numpy() - hw, 0.0), nd)
            out[f"{col}_upper"] = np.round(out[col].to_numpy() + hw, nd)
        # storage: accumulate the per-month growth-rate interval (errors assumed fully correlated)
        target, name = "storage_delta_gb", used["storage_delta_gb"]
        if cal.has(target, name):
            hw = self.half_width(target, name, rate_X)
            out["storage_gb_lower"] = np.round(storage0 + np.cumsum(np.maximum(rate - hw, 0.0) * DAYS_PER_MONTH), 1)
            out["storage_gb_upper"] = np.round(storage0 + np.cumsum((rate + hw) * DAYS_PER_MONTH), 1)
        else:
            missing.append("storage_gb")
        if missing:
            notes.append("no prediction interval for: " + ", ".join(missing))
        out.attrs["interval_coverage"] = self.interval_coverage

    # ---------------------------------------------------------- persistence
    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "forecaster.joblib.tmp"                 # write-then-rename: readers never see a partial file
        joblib.dump(self, tmp)
        os.replace(tmp, d / "forecaster.joblib")
        if self.metrics_ is not None:
            self.metrics_.to_csv(d / "evaluation.csv", index=False)
        summary = {
            "trained_through": str(self.last_date_.date()),
            "ranking": self.ranking_,
            "interval_coverage": self.interval_coverage,
            "feature_ranges": self.feature_ranges_,
            "current_state": self.current_state_,
        }
        (d / "training_summary.json").write_text(json.dumps(summary, indent=2))
        return d / "forecaster.joblib"

    @staticmethod
    def load(directory: str | Path) -> "ResourceForecaster":
        path = Path(directory) / "forecaster.joblib"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Train first: python -m ml.train")
        return joblib.load(path)


def train_from_config(cfg: Optional[dict] = None, hourly: Optional[pd.DataFrame] = None) -> ResourceForecaster:
    """Convenience: build the daily table from history and fit a forecaster."""
    from ml.dataset_generator import load_historical

    cfg = cfg or load_config()
    f = cfg["forecasting"]
    hourly = load_historical() if hourly is None else hourly
    daily = build_daily_dataset(hourly)
    return ResourceForecaster(
        candidate_models=f["candidate_models"],
        validation_fraction=f["validation_fraction"],
        seed=f["seed"],
        stacking_folds=f.get("stacking_folds", 5),
        interval_coverage=float(f.get("intervals", {}).get("coverage", 0.9)),
        extrapolation_widening=float(f.get("intervals", {}).get("extrapolation_widening", 1.0)),
    ).fit(daily)


def models_dir(cfg: Optional[dict] = None) -> Path:
    cfg = cfg or load_config()
    return resolve_path(cfg["forecasting"]["models_dir"])
