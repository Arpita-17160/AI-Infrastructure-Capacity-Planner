"""Model evaluation report (Phase 2): baselines, actual vs predicted, interval coverage.

    python -m ml.evaluation                 # print the report for the saved models, write files to models/
    python -m ml.evaluation --retrain       # retrain first (needed for model files saved before Phase 2)
    python -m ml.evaluation --no-plot       # skip the PNG

Written to models/:
    baseline_comparison.csv     every model vs the best naive baseline (skill score)
    actual_vs_predicted.csv     hold-out actuals, predictions, errors, interval hit/miss
    interval_coverage.csv       nominal vs empirical coverage of the prediction intervals
    actual_vs_predicted.png     one panel per resource

All numbers are on the chronological HOLD-OUT (the last `validation_fraction` of days), which
the models were not trained on. On the bundled synthetic data they show the pipeline works, not
real-world accuracy.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from config import load_config
from ml.forecaster import TARGET_SPECS, ResourceForecaster, models_dir
from ml.uncertainty import interval_coverage_check


def _require_phase2(fc: ResourceForecaster) -> None:
    if getattr(fc, "validation_predictions_", None) is None or getattr(fc, "baselines_", None) is None:
        raise RuntimeError("This model file predates Phase 2 (no hold-out predictions stored). "
                           "Retrain: python -m ml.train   (or python -m ml.evaluation --retrain)")


def baseline_comparison(fc: ResourceForecaster) -> pd.DataFrame:
    """Each candidate model vs the best (lowest-RMSE) driver-free baseline, per resource.

    skill = 1 - model_rmse / baseline_rmse.   > 0 beats the baseline, 0 equals it, < 0 is worse.
    `rank` is the model's rank among the candidates for that resource (1 = best).
    """
    _require_phase2(fc)
    rows = []
    for target, base in fc.baselines_.groupby("target", sort=False):
        best = base.sort_values("rmse").iloc[0]
        mods = fc.metrics_[(fc.metrics_["target"] == target) & fc.metrics_["rmse"].notna()]
        mods = mods.sort_values("rmse").reset_index(drop=True)
        for i, m in mods.iterrows():
            rows.append(dict(
                target=target, model=m["model"], rank=i + 1, rmse=m["rmse"], mae=m["mae"], mape=m["mape"],
                best_baseline=best["model"], baseline_rmse=best["rmse"],
                skill=1 - m["rmse"] / best["rmse"] if best["rmse"] > 0 else np.nan,
                beats_baseline=bool(m["rmse"] < best["rmse"]),
            ))
    return pd.DataFrame(rows)


def actual_vs_predicted(fc: ResourceForecaster, model: str | None = None) -> pd.DataFrame:
    """Hold-out actual vs predicted, one row per (target, day), for the best model of each resource
    (or for `model` if given and available). Adds the error and whether the actual fell inside
    the fitted prediction interval."""
    _require_phase2(fc)
    vp = fc.validation_predictions_
    parts = []
    for target, features in TARGET_SPECS.items():
        name = model if model else (fc.ranking_[target][0] if fc.ranking_.get(target) else None)
        g = vp[(vp["target"] == target) & (vp["model"] == name) & (vp["kind"] == "model")].copy()
        if g.empty:
            continue
        g["error"] = g["predicted"] - g["actual"]
        g["abs_pct_error"] = g["error"].abs() / g["actual"].abs().clip(lower=1e-9) * 100
        if fc.calibration_ is not None and fc.calibration_.has(target, name):
            hw = fc.calibration_.half_width(target, name)
            g["lower"], g["upper"] = g["predicted"] - hw, g["predicted"] + hw
            g["inside_interval"] = (g["actual"] >= g["lower"]) & (g["actual"] <= g["upper"])
        parts.append(g)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return out.drop(columns="kind", errors="ignore")


def coverage_table(fc: ResourceForecaster, level: float | None = None) -> pd.DataFrame:
    _require_phase2(fc)
    cov = interval_coverage_check(fc.validation_predictions_, level or fc.interval_coverage)
    best = {t: r[0] for t, r in fc.ranking_.items() if r}
    return cov[cov.apply(lambda r: best.get(r["target"]) == r["model"], axis=1)].reset_index(drop=True)


def plot_actual_vs_predicted(fc: ResourceForecaster, path: str | Path) -> Path:
    """One panel per resource: actual (black), best model (blue) with its interval band, best baseline (grey)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _require_phase2(fc)
    avp = actual_vs_predicted(fc)
    vp = fc.validation_predictions_
    targets = list(TARGET_SPECS)
    fig, axes = plt.subplots(len(targets), 1, figsize=(10, 2.6 * len(targets)), sharex=True)
    for ax, target in zip(np.atleast_1d(axes), targets):
        g = avp[avp["target"] == target].sort_values("date")
        if g.empty:
            ax.set_visible(False)
            continue
        base_name = fc.baselines_[fc.baselines_["target"] == target].sort_values("rmse").iloc[0]["model"]
        b = vp[(vp["target"] == target) & (vp["model"] == base_name)].sort_values("date")
        if "lower" in g:
            ax.fill_between(g["date"], g["lower"], g["upper"], color="#4c78a8", alpha=0.18,
                            label=f"{int(fc.interval_coverage * 100)}% interval", linewidth=0)
        ax.plot(b["date"], b["predicted"], color="#9a9a9a", lw=1.2, ls="--", label=f"baseline ({base_name})")
        ax.plot(g["date"], g["predicted"], color="#4c78a8", lw=1.6, label=f"predicted ({g['model'].iloc[0]})")
        ax.plot(g["date"], g["actual"], color="#111111", lw=1.2, label="actual")
        rm = float(np.sqrt((g["error"] ** 2).mean()))
        ax.set_title(f"{target}   RMSE {rm:.3g}   MAPE {g['abs_pct_error'].mean():.2f}%", fontsize=10, loc="left")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=4, loc="upper left", frameon=False)
    fig.suptitle("Hold-out: actual vs predicted (models were not trained on these days)", fontsize=11)
    fig.autofmt_xdate()
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def write_reports(fc: ResourceForecaster, out_dir: str | Path, plot: bool = True) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "baseline_comparison": out / "baseline_comparison.csv",
        "actual_vs_predicted": out / "actual_vs_predicted.csv",
        "interval_coverage": out / "interval_coverage.csv",
    }
    baseline_comparison(fc).to_csv(files["baseline_comparison"], index=False)
    actual_vs_predicted(fc).to_csv(files["actual_vs_predicted"], index=False)
    coverage_table(fc).to_csv(files["interval_coverage"], index=False)
    if plot:
        try:
            files["plot"] = plot_actual_vs_predicted(fc, out / "actual_vs_predicted.png")
        except ImportError:                       # matplotlib is optional: the CSVs are the real output
            print("matplotlib not installed - skipping actual_vs_predicted.png (pip install matplotlib)")
    return files


def format_report(fc: ResourceForecaster) -> str:
    comp = baseline_comparison(fc)
    lines = ["BASELINE COMPARISON (hold-out RMSE; skill = 1 - model/baseline, > 0 means it beats the baseline)"]
    for target, g in comp.groupby("target", sort=False):
        b = g.iloc[0]
        lines.append(f"\n{target}   best baseline: {b['best_baseline']} (RMSE {b['baseline_rmse']:.4g})")
        lines.append(f"  {'model':<9} {'RMSE':>10} {'MAPE %':>8} {'skill':>8}")
        for _, r in g.iterrows():
            flag = "" if r["beats_baseline"] else "   <-- does NOT beat the baseline"
            lines.append(f"  {r['model']:<9} {r['rmse']:10.4g} {r['mape']:8.2f} {r['skill']:8.2f}{flag}")

    avp = actual_vs_predicted(fc)
    lines += ["", "ACTUAL VS PREDICTED (best model per resource, hold-out)",
              f"  {'resource':<20} {'model':<9} {'days':>5} {'MAE':>9} {'RMSE':>9} {'MAPE %':>8} {'bias':>9}"]
    for target, g in avp.groupby("target", sort=False):
        e = g["error"]
        lines.append(f"  {target:<20} {g['model'].iloc[0]:<9} {len(g):5d} {e.abs().mean():9.4g} "
                     f"{np.sqrt((e**2).mean()):9.4g} {g['abs_pct_error'].mean():8.2f} {e.mean():9.3g}")

    cov = coverage_table(fc)
    lines += ["", f"PREDICTION INTERVALS (nominal {fc.interval_coverage:.0%}; calibrated on the first half of the "
                  "hold-out, scored on the second half)",
              f"  {'resource':<20} {'model':<9} {'empirical':>10} {'half-width':>11} {'test days':>10}"]
    for _, r in cov.iterrows():
        lines.append(f"  {r['target']:<20} {r['model']:<9} {r['empirical']:10.0%} {r['mean_half_width']:11.4g} "
                     f"{int(r['n_test']):10d}")
    lines.append("  (empirical well below nominal = errors growing over time = intervals too narrow)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Baselines, actual vs predicted and interval coverage")
    parser.add_argument("--retrain", action="store_true", help="retrain the models first")
    parser.add_argument("--source", default="auto", choices=["auto", "all", "synthetic", "prometheus"])
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    cfg = load_config()
    path = models_dir(cfg) / "forecaster.joblib"
    if args.retrain or not path.exists():
        from ml.dataset_generator import load_historical
        from ml.forecaster import train_from_config
        hourly = load_historical(source=args.source)
        print(f"Training on: {hourly.attrs['data_source']}")
        fc = train_from_config(cfg, hourly)
        fc.save(models_dir(cfg))
    else:
        fc = ResourceForecaster.load(models_dir(cfg))
    try:
        print(format_report(fc))
    except RuntimeError as exc:
        raise SystemExit(f"ERROR: {exc}")
    files = write_reports(fc, models_dir(cfg), plot=not args.no_plot)
    print("\nWritten: " + ", ".join(str(p) for p in files.values()))


if __name__ == "__main__":
    main()
