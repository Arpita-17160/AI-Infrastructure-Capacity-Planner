"""Prediction intervals (Phase 2).

Method: SPLIT CONFORMAL PREDICTION on the chronological hold-out.

    1. Each model is trained on the early part of the history and predicts the later
       (hold-out) part - this already happens in ResourceForecaster.evaluate().
    2. The absolute errors on the hold-out are the "conformity scores".
    3. The interval half-width for coverage c is the ceil((n+1)*c)/n quantile of those
       scores, so  prediction +/- half_width  should contain the true value about c of the time.

Why this method: it needs no distribution assumption (resource errors are not Gaussian),
no extra training, and works for every model in the comparison, including the ones
that have no native uncertainty (ridge, XGBoost, stacking).

What it does NOT cover - read before trusting the numbers:
  * It assumes future errors look like hold-out errors. A forecast far beyond the load range
    seen in training is more uncertain than that. `extrapolation_widening` (config:
    forecasting.intervals) inflates the half-width in proportion to how far the drivers are
    beyond the training maximum. That factor is a HEURISTIC, not a calibrated quantity.
  * It covers model error given the workload. Uncertainty in the workload itself (will users
    really grow 10% a month?) is not included.
  * Storage is cumulative; its interval adds up per-month rate intervals assuming errors in
    different months are perfectly correlated, which makes it deliberately wide (conservative).
  * Cost is predicted from predicted storage and network; their errors are not propagated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEFAULT_LEVELS = (0.8, 0.9, 0.95)
MIN_CALIBRATION_POINTS = 10


def conformal_half_width(abs_errors, coverage: float) -> float:
    """Split-conformal half-width for the requested coverage (finite-sample corrected)."""
    e = np.sort(np.asarray(abs_errors, dtype=float))
    e = e[np.isfinite(e)]
    n = len(e)
    if n < MIN_CALIBRATION_POINTS:
        raise ValueError(f"need at least {MIN_CALIBRATION_POINTS} calibration points, got {n}")
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between 0 and 1")
    k = min(math.ceil((n + 1) * coverage), n)          # with n points the max coverage is n/(n+1)
    return float(e[k - 1])


@dataclass
class IntervalCalibration:
    """Half-widths per (target, model, coverage), estimated from hold-out errors."""

    levels: tuple[float, ...] = DEFAULT_LEVELS
    primary: float = 0.9
    extrapolation_widening: float = 1.0
    n_points: dict[str, int] = field(default_factory=dict)                 # target -> hold-out days
    half_widths: dict[str, dict[str, dict[float, float]]] = field(default_factory=dict)

    @classmethod
    def from_validation(cls, predictions: pd.DataFrame, levels=DEFAULT_LEVELS, primary: float = 0.9,
                        extrapolation_widening: float = 1.0) -> "IntervalCalibration":
        """`predictions`: columns target, model, kind, actual, predicted (hold-out, models only)."""
        levels = tuple(sorted({*levels, primary}))
        cal = cls(levels=levels, primary=primary, extrapolation_widening=extrapolation_widening)
        models = predictions[predictions["kind"] == "model"]
        for (target, model), grp in models.groupby(["target", "model"]):
            err = (grp["actual"] - grp["predicted"]).abs().to_numpy()
            try:
                cal.half_widths.setdefault(target, {})[model] = {
                    c: conformal_half_width(err, c) for c in levels}
            except ValueError:
                continue                                                   # too few points: no interval
            cal.n_points[target] = len(grp)
        return cal

    def has(self, target: str, model: str) -> bool:
        return model in self.half_widths.get(target, {})

    def half_width(self, target: str, model: str, coverage: float | None = None) -> float:
        coverage = self.primary if coverage is None else coverage
        by_level = self.half_widths[target][model]
        if coverage not in by_level:
            raise KeyError(f"coverage {coverage} was not calibrated; available: {sorted(by_level)}")
        return by_level[coverage]

    def widening(self, ratio: np.ndarray | float) -> np.ndarray:
        """Multiplier for rows whose drivers exceed the training maximum by `ratio` (1.0 = at the max)."""
        r = np.asarray(ratio, dtype=float)
        return 1.0 + self.extrapolation_widening * np.maximum(r - 1.0, 0.0)


def interval_coverage_check(predictions: pd.DataFrame, level: float = 0.9) -> pd.DataFrame:
    """Honest check of the intervals on data the calibration did not see.

    The hold-out is split in time: the first half calibrates, the second half is scored.
    Returns per target and model: nominal coverage, empirical coverage, mean half-width.
    Empirical coverage near `level` = well calibrated; clearly below = intervals too narrow
    (errors are growing over time - a drift symptom); clearly above = intervals wider than needed.
    """
    rows = []
    models = predictions[predictions["kind"] == "model"]
    for (target, model), grp in models.groupby(["target", "model"], sort=False):
        grp = grp.sort_values("date")
        half = len(grp) // 2
        calib, test = grp.iloc[:half], grp.iloc[half:]
        if len(calib) < MIN_CALIBRATION_POINTS or test.empty:
            continue
        hw = conformal_half_width((calib["actual"] - calib["predicted"]).abs(), level)
        inside = ((test["actual"] - test["predicted"]).abs() <= hw)
        rows.append(dict(target=target, model=model, nominal=level, empirical=float(inside.mean()),
                         n_calibration=len(calib), n_test=len(test), mean_half_width=hw))
    return pd.DataFrame(rows, columns=["target", "model", "nominal", "empirical",
                                       "n_calibration", "n_test", "mean_half_width"])
