"""The historical dataset: synthetic baseline + real Prometheus rows (Phase 1).

`data/historical_metrics.csv` has the columns in `DATASET_COLUMNS` plus a
`source` column telling where each hourly row came from:

    synthetic    produced by ml.dataset_generator
    prometheus   scraped from a real workload by ml.ingest_prometheus

A file without a `source` column (the original format) is read as synthetic.

Why the source matters: real and synthetic rows come from different systems
(different traffic level, user count, hardware). Training one model across
the join would learn the jump between them, not the workload. So by default
(`source="auto"`) the pipeline trains on ONE of them: real data once there are
enough complete days of it (history.min_real_days), the synthetic baseline
before that.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd

from config import load_config, resolve_path
from ml.dataset_generator import DATASET_COLUMNS

SOURCE_COLUMN = "source"
SYNTHETIC = "synthetic"
PROMETHEUS = "prometheus"
HISTORY_COLUMNS = DATASET_COLUMNS + [SOURCE_COLUMN]
MIN_SAMPLES_PER_DAY = 20          # same rule as ml.preprocessing.build_daily_dataset


def history_path(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return resolve_path(cfg.get("history", {}).get("path", "data/historical_metrics.csv"))


def read_history(path: str | Path | None = None) -> pd.DataFrame:
    """Read the CSV with parsed timestamps; adds source='synthetic' if the column is absent."""
    path = Path(path) if path else history_path()
    df = pd.read_csv(path, parse_dates=["timestamp"])
    if SOURCE_COLUMN not in df.columns:
        df[SOURCE_COLUMN] = SYNTHETIC
    df[SOURCE_COLUMN] = df[SOURCE_COLUMN].fillna(SYNTHETIC)
    return df


def complete_days(df: pd.DataFrame) -> int:
    """Number of calendar days that have at least MIN_SAMPLES_PER_DAY hourly rows."""
    if df.empty:
        return 0
    per_day = df.set_index("timestamp").resample("D")["users"].count()
    return int((per_day >= MIN_SAMPLES_PER_DAY).sum())


def select_training_data(df: pd.DataFrame, source: str = "auto", min_real_days: int = 30) -> pd.DataFrame:
    """Pick the rows the models should train on. See the module docstring.

    source: "auto" | "all" | "synthetic" | "prometheus"
    """
    if source not in ("auto", "all", SYNTHETIC, PROMETHEUS):
        raise ValueError(f"source must be auto, all, synthetic or prometheus, got {source!r}")
    real = df[df[SOURCE_COLUMN] == PROMETHEUS]
    synth = df[df[SOURCE_COLUMN] != PROMETHEUS]

    if source == "all":
        chosen, label = df, "all rows (synthetic + prometheus)"
    elif source == SYNTHETIC:
        chosen, label = synth, SYNTHETIC
    elif source == PROMETHEUS:
        chosen, label = real, PROMETHEUS
    else:  # auto
        n_days = complete_days(real)
        if n_days >= min_real_days:
            chosen, label = real, f"{PROMETHEUS} ({n_days} complete days)"
        elif synth.empty:
            chosen, label = real, f"{PROMETHEUS} (only {n_days} complete days, below the {min_real_days}-day target)"
        else:
            chosen = synth
            label = (f"{SYNTHETIC} (real data has {n_days} of {min_real_days} complete days needed; "
                     f"{len(real)} {PROMETHEUS} rows are stored but not used yet)")
    chosen = chosen.sort_values("timestamp").reset_index(drop=True)
    chosen.attrs["data_source"] = label
    return chosen


def append_real_rows(new_rows: pd.DataFrame, path: str | Path | None = None, source: str = PROMETHEUS) -> dict:
    """Merge hourly rows (columns = DATASET_COLUMNS) into the historical CSV.

    * rows are keyed by `timestamp`; a new row replaces an existing one for the same hour,
      so re-running an ingest over an overlapping window is safe (idempotent);
    * the first time a file without a `source` column is touched, it is copied to
      `<name>.pre_phase1.csv` so the original is never lost;
    * the file is replaced atomically (written to a temp file first).
    """
    path = Path(path) if path else history_path()
    missing = set(DATASET_COLUMNS) - set(new_rows.columns)
    if missing:
        raise ValueError(f"new rows are missing columns: {sorted(missing)}")
    new = new_rows[DATASET_COLUMNS].copy()
    new["timestamp"] = pd.to_datetime(new["timestamp"])
    new[SOURCE_COLUMN] = source

    if path.exists():
        header = path.read_text(encoding="utf-8").split("\n", 1)[0].strip().split(",")
        if SOURCE_COLUMN not in header:
            backup = path.with_name(path.stem + ".pre_phase1.csv")
            if not backup.exists():
                shutil.copy2(path, backup)
        old = read_history(path)
    else:
        old = pd.DataFrame(columns=HISTORY_COLUMNS)
        old["timestamp"] = pd.to_datetime(old["timestamp"])

    existing_ts = set(old["timestamp"])
    replaced = int(new["timestamp"].isin(existing_ts).sum())
    combined = pd.concat([old[HISTORY_COLUMNS], new[HISTORY_COLUMNS]], ignore_index=True)
    combined = (combined.drop_duplicates("timestamp", keep="last")
                        .sort_values("timestamp").reset_index(drop=True))

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    combined.to_csv(tmp, index=False)
    os.replace(tmp, path)

    real = combined[combined[SOURCE_COLUMN] == PROMETHEUS]
    return {
        "path": str(path),
        "rows_received": len(new),
        "rows_replaced": replaced,
        "rows_added": len(new) - replaced,
        "total_rows": len(combined),
        "real_rows": len(real),
        "real_complete_days": complete_days(real),
    }


def last_real_timestamp(path: str | Path | None = None) -> pd.Timestamp | None:
    path = Path(path) if path else history_path()
    if not path.exists():
        return None
    df = read_history(path)
    real = df[df[SOURCE_COLUMN] == PROMETHEUS]
    return None if real.empty else real["timestamp"].max()
