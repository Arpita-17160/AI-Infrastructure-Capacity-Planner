"""Preprocessing for the forecasting models (Phase 6).

Hourly metrics -> one row per day. Capacity planning cares about PEAKS, so:

    cpu_peak_percent     95th percentile of the day's hourly CPU
    ram_peak_gb          maximum of the day's hourly RAM
    network_peak_mbps    95th percentile of the day's hourly network
    storage_gb           end-of-day storage
    storage_delta_gb     storage added that day (learned as a RATE, then
                         accumulated - a level can't be extrapolated safely)
    cost_usd             mean monthly run-rate cost over the day

    users, avg_rps       drivers: mean users and mean requests/sec that day
"""
from __future__ import annotations

import pandas as pd

DAILY_COLUMNS = [
    "date",
    "users",
    "avg_rps",
    "cpu_peak_percent",
    "ram_peak_gb",
    "network_peak_mbps",
    "storage_gb",
    "storage_delta_gb",
    "cost_usd",
]


def _p95(s: pd.Series) -> float:
    return float(s.quantile(0.95))


def build_daily_dataset(hourly: pd.DataFrame, min_samples_per_day: int = 20) -> pd.DataFrame:
    """Aggregate an hourly historical DataFrame into the daily training table.

    Days with fewer than `min_samples_per_day` samples (e.g. a partial first or
    last day in real data) are dropped so they cannot distort daily peaks.
    """
    df = hourly.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    grouped = df.set_index("timestamp").resample("D")

    daily = pd.DataFrame(
        {
            "users": grouped["users"].mean(),
            "avg_rps": grouped["requests_per_second"].mean(),
            "cpu_peak_percent": grouped["cpu_usage_percent"].apply(_p95),
            "ram_peak_gb": grouped["memory_usage_gb"].max(),
            "network_peak_mbps": grouped["network_mbps"].apply(_p95),
            "storage_gb": grouped["storage_used_gb"].last(),
            "cost_usd": grouped["cloud_cost_usd"].mean(),
        }
    )
    daily["n_samples"] = grouped["users"].count()
    daily = daily[daily["n_samples"] >= min_samples_per_day].drop(columns="n_samples")
    # diff AFTER dropping partial days so the delta spans real consecutive days
    # Real data can have gaps (collector down for a day). Divide by the number of days
    # between rows so a 3-day gap is not read as one day of 3x growth.
    gap_days = daily.index.to_series().diff().dt.days
    daily["storage_delta_gb"] = daily["storage_gb"].diff() / gap_days
    daily = daily.dropna().reset_index().rename(columns={"timestamp": "date"})
    return daily[DAILY_COLUMNS]


def chronological_split(daily: pd.DataFrame, validation_fraction: float):
    """Split by time (never shuffle time series). Returns (train, validation)."""
    if not 0 < validation_fraction < 0.9:
        raise ValueError("validation_fraction must be between 0 and 0.9")
    cut = int(len(daily) * (1 - validation_fraction))
    return daily.iloc[:cut].reset_index(drop=True), daily.iloc[cut:].reset_index(drop=True)
