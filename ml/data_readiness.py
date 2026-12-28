"""Is the real (Prometheus) history good enough to validate the forecasting models?

    python -m ml.data_readiness                    # check data/historical_metrics.csv
    python -m ml.data_readiness --history path.csv

Row counts alone say little. This checks what actually decides whether a model can be validated:

  * quantity   complete days of real data vs history.min_real_days, and the train/validation split
               that validation_fraction would produce on them
  * coverage   missing hours / gaps inside the real window
  * signal     columns that never change (a constant `users` or `requests_per_second` gives the
               models nothing to learn from), and the dead-sensor case (network always 0)
  * pollution  hours with a DB outage / restart show up as rps collapses; listed so you can decide

Exit code 0 = ready for validation, 1 = not ready (the reasons are printed).
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from config import load_config
from ml.history_store import MIN_SAMPLES_PER_DAY, PROMETHEUS, complete_days, history_path, read_history

SIGNAL_COLUMNS = ["users", "requests_per_second", "cpu_usage_percent", "memory_usage_gb",
                  "storage_used_gb", "network_mbps"]
MIN_TRAIN_DAYS = 14          # at least two full weeks, so a weekly pattern is seen twice
MIN_VALIDATION_DAYS = 7      # one full week held out


def assess(df: pd.DataFrame, min_real_days: int, validation_fraction: float) -> dict:
    real = df[df["source"] == PROMETHEUS].sort_values("timestamp")
    out: dict = {"real_rows": len(real), "problems": [], "notes": []}
    if real.empty:
        out["problems"].append("no real (prometheus) rows yet")
        out.update(complete_days=0, ready=False)
        return out

    t0, t1 = real["timestamp"].min(), real["timestamp"].max()
    span_hours = int((t1 - t0) / pd.Timedelta(hours=1)) + 1
    days = complete_days(real)
    out.update(first=str(t0), last=str(t1), span_hours=span_hours,
               coverage_pct=round(100 * len(real) / span_hours, 1), complete_days=days)

    # gaps
    gaps = real["timestamp"].diff().dropna()
    big = gaps[gaps > pd.Timedelta(hours=1)]
    out["gaps"] = [{"after": str(real.loc[i - 1, "timestamp"]) if (i - 1) in real.index else None,
                    "hours_missing": int(g / pd.Timedelta(hours=1)) - 1} for i, g in big.items()]
    if out["coverage_pct"] < 90:
        out["problems"].append(f"only {out['coverage_pct']}% of hours between first and last row exist "
                               f"({len(out['gaps'])} gap(s)) - the collector/Prometheus was down or idle")

    # quantity
    train_days = int(days * (1 - validation_fraction))
    val_days = days - train_days
    out.update(train_days=train_days, validation_days=val_days)
    if days < min_real_days:
        out["problems"].append(f"{days} complete days; the pipeline switches to real data at {min_real_days} "
                               f"({min_real_days - days} more needed)")
    if train_days < MIN_TRAIN_DAYS or val_days < MIN_VALIDATION_DAYS:
        out["problems"].append(f"split would be {train_days} train / {val_days} validation days; "
                               f"want >= {MIN_TRAIN_DAYS} / >= {MIN_VALIDATION_DAYS} for a meaningful hold-out")

    # signal
    dead = {}
    for col in SIGNAL_COLUMNS:
        s = real[col]
        if len(s) >= 3 and s.nunique() == 1:
            dead[col] = float(s.iloc[0])
    out["constant_columns"] = dead
    for col, v in dead.items():
        out["problems"].append(f"'{col}' is constant ({v}) over all real rows - nothing to learn from")
    if (real["network_mbps"] == 0).all():
        out["problems"].append("network_mbps is 0 in every real row - network cannot be forecast from it")

    # pollution: hours where traffic collapsed relative to the median of busy hours
    busy = real.loc[real["requests_per_second"] > 0, "requests_per_second"]
    if len(busy) >= 5:
        floor = busy.median() * 0.3
        low = real[real["requests_per_second"] < floor]
        out["low_traffic_hours"] = [str(t) for t in low["timestamp"]]
        if len(low):
            out["notes"].append(f"{len(low)} hour(s) with traffic < 30% of the median (outage / restart / load test off): "
                                + ", ".join(f"{t:%m-%d %H:00}" for t in low["timestamp"]))
    out["ready"] = not out["problems"]
    return out


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Check real history readiness for model validation")
    ap.add_argument("--history", default=None)
    args = ap.parse_args()
    path = args.history or history_path(cfg)
    min_days = int(cfg["history"]["min_real_days"])
    frac = float(cfg["forecasting"]["validation_fraction"])
    r = assess(read_history(path), min_days, frac)

    print(f"Dataset: {path}")
    print(f"Real rows: {r['real_rows']}   complete days (>= {MIN_SAMPLES_PER_DAY} hourly rows): {r['complete_days']} / {min_days}")
    if r["real_rows"]:
        print(f"Window: {r['first']} -> {r['last']} ({r['span_hours']} h, {r['coverage_pct']}% of hours present)")
        print(f"Hold-out split at validation_fraction={frac}: {r['train_days']} train / {r['validation_days']} validation days")
    for n in r["notes"]:
        print(f"  note: {n}")
    if r["ready"]:
        print("\nREADY: enough clean real data to validate the models.")
    else:
        print("\nNOT READY:")
        for p in r["problems"]:
            print(f"  - {p}")
    sys.exit(0 if r["ready"] else 1)


if __name__ == "__main__":
    main()
