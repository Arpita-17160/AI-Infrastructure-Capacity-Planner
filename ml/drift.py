"""Model drift detection (Phase 2).

    python -m ml.drift                       # new days since the models were trained vs the training period
    python -m ml.drift --since 2026-11-01    # treat data from this date as the "current" window
    python -m ml.drift --last-days 30        # last 30 days vs everything before (see the caveat below)
    python -m ml.drift --json                # machine-readable; add --fail-on-drift for a cron exit code

Two different questions are answered separately, because they mean different things:

1. PERFORMANCE DRIFT - "are the deployed model's predictions getting worse?"  This is what
   decides the overall status. For each resource the model in use predicts the current days
   from their own users / traffic, and its errors are compared with the hold-out errors from
   training:
       rmse_ratio  = current RMSE / hold-out RMSE
       bias_ratio  = |mean error| / hold-out RMSE      (a one-sided miss that rmse can hide)
       coverage    = share of actuals inside the prediction interval (nominal 90%)
2. DATA (covariate) DRIFT - "does the input look different from what the model learned on?"
       PSI (population stability index), two-sample KS test, and the % of current days where a
       driver exceeds the training maximum. In a growing system this will fire, because growth
       IS a change in distribution. It can raise the status to "warning" at most: it says "the
       model is extrapolating, watch performance", not "the model is wrong".

Status per check: ok < warning < drift. Overall status is the worst performance status, raised to
at least "warning" by data drift. "insufficient_data" if there are fewer than drift.min_days
days to judge - 1-2 days of noisy data must not trigger a retrain.

Caveats
  * With the default window (days AFTER the training date) the check is genuinely out-of-sample.
    With --last-days the model has already seen those days, so performance numbers are
    optimistic (reported as in_sample=True); use it for data drift and as a smoke test.
  * Thresholds are starting points (config.yaml -> drift), not statistical guarantees. Daily
    errors are autocorrelated, so do not read the ratios as p-values.
  * Detects change in the relationship between workload and resources and in the workload's
    distribution. It cannot tell you WHY (new release, new hardware, a different mix of traffic).
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

from config import load_config
from ml.forecaster import TARGET_SPECS, ResourceForecaster, models_dir

STATUS_ORDER = {"ok": 0, "warning": 1, "drift": 2}
DATA_COLUMNS = ["users", "avg_rps", "cpu_peak_percent", "ram_peak_gb", "network_peak_mbps", "storage_delta_gb"]
DRIVERS = ["users", "avg_rps"]          # inputs; the rest are outputs (their shift is reported, not judged)


@dataclass
class DriftThresholds:
    min_days: int = 7
    psi_warning: float = 0.10
    psi_drift: float = 0.25
    ks_alpha: float = 0.01
    out_of_range_warning_pct: float = 25.0
    rmse_warning: float = 1.5
    rmse_drift: float = 2.5
    bias_warning: float = 0.5
    bias_drift: float = 1.0
    coverage_warning: float = 0.75
    coverage_drift: float = 0.60

    @classmethod
    def from_config(cls, cfg: Optional[dict] = None) -> "DriftThresholds":
        d = (cfg or load_config()).get("drift", {})
        g = lambda k, sub, default: float(d.get(k, {}).get(sub, default))          # noqa: E731
        return cls(
            min_days=int(d.get("min_days", 7)),
            psi_warning=g("psi", "warning", 0.10), psi_drift=g("psi", "drift", 0.25),
            ks_alpha=float(d.get("ks_alpha", 0.01)),
            out_of_range_warning_pct=float(d.get("out_of_range_warning_pct", 25)),
            rmse_warning=g("rmse_ratio", "warning", 1.5), rmse_drift=g("rmse_ratio", "drift", 2.5),
            bias_warning=g("bias_ratio", "warning", 0.5), bias_drift=g("bias_ratio", "drift", 1.0),
            coverage_warning=g("interval_coverage", "warning", 0.75),
            coverage_drift=g("interval_coverage", "drift", 0.60),
        )


# ---------------------------------------------------------------- statistics
def psi(reference, current, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index. Bin edges are reference quantiles; values outside the reference
    range fall into the first / last bin. Rule of thumb: < 0.1 stable, 0.1-0.25 moderate, > 0.25 large."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) < 2 or len(cur) < 1:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                                   # (near-)constant reference
        return 0.0 if np.allclose(cur, ref[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, bins=edges)[0] / len(ref)
    q = np.histogram(cur, bins=edges)[0] / len(cur)
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def _worst(*statuses: str) -> str:
    return max(statuses, key=lambda s: STATUS_ORDER[s])


def _level(value: float, warning: float, drift: float, higher_is_worse: bool = True) -> str:
    if not np.isfinite(value):
        return "ok"
    if not higher_is_worse:
        value, warning, drift = -value, -warning, -drift
    return "drift" if value >= drift else "warning" if value >= warning else "ok"


# ---------------------------------------------------------------- data drift
def data_drift(reference: pd.DataFrame, current: pd.DataFrame, th: DriftThresholds) -> dict[str, dict[str, Any]]:
    out = {}
    for col in DATA_COLUMNS:
        ref, cur = reference[col].dropna(), current[col].dropna()
        if len(ref) < 2 or len(cur) < 2:
            continue
        ks = stats.ks_2samp(ref, cur)
        p = psi(ref, cur)
        above = float((cur > ref.max()).mean() * 100)
        below = float((cur < ref.min()).mean() * 100)
        row = {
            "reference_mean": float(ref.mean()), "current_mean": float(cur.mean()),
            "mean_shift_pct": float((cur.mean() - ref.mean()) / abs(ref.mean()) * 100) if ref.mean() else None,
            "psi": p, "ks_statistic": float(ks.statistic), "ks_p_value": float(ks.pvalue),
            "pct_above_training_max": above, "pct_below_training_min": below,
            "is_driver": col in DRIVERS,
        }
        row["status"] = _worst(_level(p, th.psi_warning, th.psi_drift),
                               "warning" if (ks.pvalue < th.ks_alpha and p >= th.psi_warning) else "ok")
        out[col] = row
    return out


# --------------------------------------------------------- performance drift
def performance_drift(fc: ResourceForecaster, current: pd.DataFrame, th: DriftThresholds) -> dict[str, dict[str, Any]]:
    """Score the deployed model on `current` days (columns of the daily table)."""
    out = {}
    cal = getattr(fc, "calibration_", None)
    for target, features in TARGET_SPECS.items():
        notes: list[str] = []
        name, model = fc._pick(target, current[features], notes)       # same guard the forecast uses
        pred = model.predict(current[features], current["date"])
        err = pred - current[target].to_numpy()

        ref = fc.metrics_[(fc.metrics_["target"] == target) & (fc.metrics_["model"] == name)]
        ref_rmse = float(ref["rmse"].iloc[0]) if len(ref) else float("nan")
        rmse_now = float(np.sqrt(np.mean(err ** 2)))
        denom = max(ref_rmse, 1e-12)
        ratio, bias_ratio = rmse_now / denom, abs(float(err.mean())) / denom

        coverage = None
        if cal is not None and cal.has(target, name):
            hw = fc.half_width(target, name, current[features])
            coverage = float(np.mean(np.abs(err) <= hw))

        s_rmse = _level(ratio, th.rmse_warning, th.rmse_drift)
        s_bias = _level(bias_ratio, th.bias_warning, th.bias_drift)
        s_cov = _level(coverage, th.coverage_warning, th.coverage_drift, higher_is_worse=False) \
            if coverage is not None else "ok"
        out[target] = {
            "model": name, "n_days": int(len(err)),
            "holdout_rmse": ref_rmse, "current_rmse": rmse_now, "rmse_ratio": ratio,
            "mean_error": float(err.mean()), "bias_ratio": bias_ratio,
            "interval_coverage": coverage,
            "checks": {"rmse": s_rmse, "bias": s_bias, "coverage": s_cov},
            "status": _worst(s_rmse, s_bias, s_cov),
            "notes": notes,
        }
    return out


# -------------------------------------------------------------------- report
@dataclass
class DriftReport:
    status: str                                   # ok | warning | drift | insufficient_data
    mode: str                                     # "new_data" | "window"
    in_sample: bool
    reference_period: tuple[str, str]
    current_period: Optional[tuple[str, str]]
    n_reference_days: int
    n_current_days: int
    data: dict[str, dict[str, Any]] = field(default_factory=dict)
    performance: dict[str, dict[str, Any]] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    recommendation: str = ""

    def to_dict(self) -> dict[str, Any]:
        from ml.pipeline import to_jsonable
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["reference_period"], d["current_period"] = list(self.reference_period), \
            list(self.current_period) if self.current_period else None
        return to_jsonable(d)

    def format(self) -> str:
        L = [f"MODEL DRIFT REPORT   status: {self.status.upper()}",
             f"  reference: {self.reference_period[0]} -> {self.reference_period[1]}  ({self.n_reference_days} days)"]
        if self.current_period:
            L.append(f"  current:   {self.current_period[0]} -> {self.current_period[1]}  "
                     f"({self.n_current_days} days)" + ("   [IN-SAMPLE: model already saw these days]"
                                                         if self.in_sample else ""))
        else:
            L.append("  current:   no days after the training date yet")
        if self.performance:
            L += ["", "Performance (deployed model vs its hold-out error)",
                  f"  {'resource':<20} {'model':<9} {'RMSE x':>7} {'bias x':>7} {'in 90% int.':>11}  status"]
            for t, r in self.performance.items():
                cov = "n/a" if r["interval_coverage"] is None else f"{r['interval_coverage']:.0%}"
                L.append(f"  {t:<20} {r['model']:<9} {r['rmse_ratio']:7.2f} {r['bias_ratio']:7.2f} {cov:>11}  {r['status']}")
        if self.data:
            L += ["", "Data drift (reference vs current)",
                  f"  {'column':<20} {'mean shift':>10} {'PSI':>6} {'KS p':>8} {'>train max':>10}  status"]
            for c, r in self.data.items():
                sh = "n/a" if r["mean_shift_pct"] is None else f"{r['mean_shift_pct']:+.1f}%"
                tag = "" if r["is_driver"] else "  (output)"
                L.append(f"  {c:<20} {sh:>10} {r['psi']:6.2f} {r['ks_p_value']:8.1g} "
                         f"{r['pct_above_training_max']:9.0f}%  {r['status']}{tag}")
        if self.reasons:
            L += [""] + [f"- {x}" for x in self.reasons]
        if self.recommendation:
            L += ["", "Recommendation: " + self.recommendation]
        return "\n".join(L)


def detect_drift(fc: ResourceForecaster, daily: pd.DataFrame, current_start: Optional[pd.Timestamp] = None,
                 last_days: Optional[int] = None, thresholds: Optional[DriftThresholds] = None) -> DriftReport:
    """Compare recent days with what the forecaster was trained on.

    daily           the daily table (ml.preprocessing.build_daily_dataset) including NEW days
    current_start   first day of the "current" window (default: the day after training ended)
    last_days       alternative: current = the last N days of `daily`, reference = everything before
    """
    th = thresholds or DriftThresholds.from_config()
    daily = daily.sort_values("date").reset_index(drop=True)
    daily["date"] = pd.to_datetime(daily["date"])
    trained_through = pd.Timestamp(fc.last_date_)

    if last_days:
        cut = daily["date"].iloc[max(len(daily) - last_days, 0)]
        mode = "window"
    else:
        cut = pd.Timestamp(current_start) if current_start is not None else trained_through + pd.Timedelta(days=1)
        mode = "new_data"
    reference, current = daily[daily["date"] < cut], daily[daily["date"] >= cut]
    in_sample = bool((current["date"] <= trained_through).any())

    ref_period = (str(reference["date"].min().date()), str(reference["date"].max().date())) if len(reference) else ("", "")
    cur_period = (str(current["date"].min().date()), str(current["date"].max().date())) if len(current) else None
    report = DriftReport(status="ok", mode=mode, in_sample=in_sample, reference_period=ref_period,
                         current_period=cur_period, n_reference_days=len(reference), n_current_days=len(current))

    if len(current) < th.min_days or len(reference) < th.min_days:
        # too few days for PSI / KS / error ratios to mean anything (PSI saturates at ~8 with 3 days)
        report.status = "insufficient_data"
        hint = "; run the ingest first: python -m ml.ingest_prometheus" if mode == "new_data" else ""
        report.reasons.append(f"only {len(current)} current and {len(reference)} reference day(s); "
                              f"need >= {th.min_days} of each - keep collecting{hint}")
        report.recommendation = "No action yet."
        return report

    report.data = data_drift(reference, current, th)
    report.performance = performance_drift(fc, current, th)

    perf_status = _worst("ok", *[r["status"] for r in report.performance.values()])
    drivers = [r for c, r in report.data.items() if r["is_driver"]]
    data_flag = any(r["status"] != "ok" or r["pct_above_training_max"] >= th.out_of_range_warning_pct for r in drivers)
    report.status = _worst(perf_status, "warning" if data_flag else "ok")

    for t, r in report.performance.items():
        if r["status"] != "ok":
            bad = [k for k, v in r["checks"].items() if v != "ok"]
            report.reasons.append(f"{t}: {r['status']} ({', '.join(bad)}) - RMSE {r['rmse_ratio']:.1f}x hold-out, "
                                  f"mean error {r['mean_error']:+.3g}")
    for c, r in report.data.items():
        if r["is_driver"] and (r["status"] != "ok" or r["pct_above_training_max"] >= th.out_of_range_warning_pct):
            report.reasons.append(f"{c}: input distribution shifted (PSI {r['psi']:.2f}, {r['pct_above_training_max']:.0f}% "
                                  f"of days above the training maximum) - the model is extrapolating")
    if in_sample:
        report.reasons.append("window overlaps the training period: performance figures are optimistic")

    report.recommendation = {
        "drift": "Retrain on recent data (python -m ml.ingest_prometheus --retrain  or  python -m ml.train) "
                 "and re-check the forecast; treat current capacity forecasts as unreliable until then.",
        "warning": "Watch closely; re-run this check after more data arrives and consider retraining "
                   "if the status persists.",
        "ok": "No drift detected; the models still describe the workload.",
    }[report.status]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect model / data drift")
    parser.add_argument("--data", default=None, help="hourly historical CSV (default: history.path)")
    parser.add_argument("--source", default="auto", choices=["auto", "all", "synthetic", "prometheus"])
    parser.add_argument("--since", help="first day of the current window (default: day after training)")
    parser.add_argument("--last-days", type=int, help="current = last N days of data (in-sample, see docstring)")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--fail-on-drift", action="store_true", help="exit 2 if status is drift (for cron/CI)")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    cfg = load_config()
    from ml.dataset_generator import load_historical
    from ml.preprocessing import build_daily_dataset
    fc = ResourceForecaster.load(models_dir(cfg))
    hourly = load_historical(args.data, source=args.source)
    report = detect_drift(fc, build_daily_dataset(hourly),
                          current_start=pd.Timestamp(args.since) if args.since else None,
                          last_days=args.last_days)
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.format())
    if args.fail_on_drift and report.status == "drift":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
