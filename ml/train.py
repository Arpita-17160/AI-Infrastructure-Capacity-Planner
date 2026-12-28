"""Train the resource forecasters and save them to models/.

    python -m ml.train
"""
from __future__ import annotations

import argparse
import warnings

import pandas as pd

from config import load_config
from ml.forecaster import models_dir, train_from_config


def format_comparison(metrics: pd.DataFrame) -> str:
    """Readable per-resource comparison of every model (lower = better)."""
    lines = []
    for target, grp in metrics.groupby("target", sort=False):
        lines.append(f"\n{target}")
        lines.append(f"  {'model':<9} {'MAE':>9} {'RMSE':>9} {'MAPE %':>8}   extrapolates")
        for _, r in grp.sort_values("rmse", na_position="last").iterrows():
            if r["error"]:
                lines.append(f"  {r['model']:<9} FAILED: {r['error']}")
                continue
            lines.append(
                f"  {r['model']:<9} {r['mae']:9.3f} {r['rmse']:9.3f} {r['mape']:8.2f}   "
                f"{'yes' if r['extrapolates'] else 'NO'}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train resource forecasting models")
    parser.add_argument("--data", default=None, help="hourly historical CSV (default: data/historical_metrics.csv)")
    parser.add_argument("--source", default="auto", choices=["auto", "all", "synthetic", "prometheus"],
                        help="which rows to train on (default auto: real Prometheus data once "
                             "history.min_real_days complete days exist, else synthetic)")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    cfg = load_config()

    from ml.dataset_generator import load_historical
    hourly = load_historical(args.data, source=args.source)
    print(f"Training data: {hourly.attrs['data_source']}  ({len(hourly):,} hourly rows)")

    print("Training and comparing models on a chronological hold-out ...")
    fc = train_from_config(cfg, hourly)

    print(format_comparison(fc.metrics_))
    print("\nBest model per resource (lowest validation RMSE):")
    for target, ranking in fc.ranking_.items():
        print(f"  {target:<20} {ranking[0]}")

    path = fc.save(models_dir(cfg))
    print(f"\nSaved -> {path}")

    # Phase 2: baselines, actual vs predicted, prediction-interval coverage
    from ml.evaluation import format_report as phase2_report, write_reports
    print("\n" + phase2_report(fc))
    files = write_reports(fc, models_dir(cfg))
    print("\nReports: " + ", ".join(str(f) for f in files.values()))


if __name__ == "__main__":
    main()
