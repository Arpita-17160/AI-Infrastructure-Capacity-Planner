"""Synthetic historical dataset generator (Phase 3).

Produces hourly infrastructure metrics for `days` days so the forecasting
models (Phase 6) have something to learn from before real Prometheus data
exists.

IMPORTANT: this data is SYNTHETIC. Accuracy measured on it shows the pipeline
works; it does not prove real-world accuracy. Once you have real data (see
monitoring/collector.py, which logs to CSV), point the loaders at that file
instead - the column names are identical.

Run from the project root:
    python -m ml.dataset_generator
    python -m ml.dataset_generator --days 730 --seed 7
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import load_config, resolve_path

DATASET_COLUMNS = [
    "timestamp",
    "users",
    "requests_per_second",
    "cpu_usage_percent",
    "memory_usage_gb",
    "memory_usage_percent",
    "storage_used_gb",
    "network_mbps",
    "database_size_gb",
    "cloud_cost_usd",
]


@dataclass(frozen=True)
class Coefficients:
    """The 'hidden relationships' between users, traffic and resources.

    Documented in one place so you can see exactly what the ML models are
    expected to rediscover.
    """

    rps_per_user: float = 0.004          # average requests/sec contributed by each user
    cpu_base: float = 10.0               # idle CPU %
    cpu_per_rps: float = 0.75            # CPU % added per request/sec
    ram_base_gb: float = 4.0             # OS + app baseline
    ram_per_user_gb: float = 0.0007
    ram_per_rps_gb: float = 0.025
    files_start_gb: float = 140.0
    files_gb_per_user_day: float = 0.000015
    db_start_gb: float = 80.0
    db_gb_per_user_day: float = 0.000017
    net_base_mbps: float = 20.0
    net_per_rps_mbps: float = 7.5
    cost_base: float = 1200.0
    cost_per_storage_gb: float = 1.4
    cost_per_mbps: float = 0.45
    cost_per_user: float = 0.03
    spike_probability: float = 0.003     # chance per hour of a traffic spike
    weekend_factor: float = 0.8


def _diurnal_profile(hours: np.ndarray) -> np.ndarray:
    """Traffic multiplier by hour of day (peak mid-afternoon), mean = 1."""
    def raw(h):
        return 0.3 + 0.7 * np.exp(-0.5 * ((h - 14) / 4.5) ** 2)

    return raw(hours) / raw(np.arange(24)).mean()


def generate_dataset(
    days: int = 365,
    start_date: str = "2025-09-01",
    start_users: int = 6000,
    monthly_growth_pct: float = 4.5,
    seed: int = 42,
    ram_cap_gb: float = 16.0,
    coeffs: Coefficients | None = None,
) -> pd.DataFrame:
    """Return an hourly DataFrame with the columns in DATASET_COLUMNS."""
    c = coeffs or Coefficients()
    rng = np.random.default_rng(seed)

    idx = pd.date_range(start_date, periods=days * 24, freq="h")
    n = len(idx)
    t_days = np.arange(n) / 24.0

    # --- users: compound monthly growth + small day-to-day jitter ---------
    growth = monthly_growth_pct / 100.0
    users = start_users * (1 + growth) ** (t_days / 30.4375)
    users = users * (1 + np.repeat(rng.normal(0, 0.004, days), 24))
    users = np.round(users)

    # --- traffic: users x daily pattern x weekend dip x noise x spikes ----
    diurnal = _diurnal_profile(idx.hour.values)
    weekend = np.where(idx.dayofweek.values >= 5, c.weekend_factor, 1.0)
    rps = users * c.rps_per_user * diurnal * weekend * rng.lognormal(0, 0.06, n)
    spikes = rng.random(n) < c.spike_probability
    rps = rps * np.where(spikes, rng.uniform(1.3, 1.8, n), 1.0)

    # --- CPU: driven by current traffic -----------------------------------
    cpu = c.cpu_base + c.cpu_per_rps * rps + rng.normal(0, 2.5, n)
    cpu = np.clip(cpu, 1, 100)

    # --- RAM: driven by users plus recent traffic (memory is 'sticky') ----
    rps_smooth = pd.Series(rps).ewm(span=6).mean().to_numpy()
    ram = (
        c.ram_base_gb
        + c.ram_per_user_gb * users
        + c.ram_per_rps_gb * rps_smooth
        + rng.normal(0, 0.15, n)
    )
    ram = np.clip(ram, 1, ram_cap_gb)

    # --- storage + database: cumulative, monotonic, grow with users -------
    files_growth = np.cumsum(users * c.files_gb_per_user_day / 24 * rng.lognormal(0, 0.1, n))
    db_growth = np.cumsum(users * c.db_gb_per_user_day / 24 * rng.lognormal(0, 0.1, n))
    db_size = c.db_start_gb + db_growth
    storage = c.files_start_gb + files_growth + db_size

    # --- network ----------------------------------------------------------
    network = (c.net_base_mbps + c.net_per_rps_mbps * rps) * rng.normal(1, 0.04, n)
    network = np.clip(network, 1, None)

    # --- cost: monthly run-rate in USD ------------------------------------
    net_smooth = pd.Series(network).ewm(span=24).mean().to_numpy()
    cost = (
        c.cost_base
        + c.cost_per_storage_gb * storage
        + c.cost_per_mbps * net_smooth
        + c.cost_per_user * users
    )

    df = pd.DataFrame(
        {
            "timestamp": idx,
            "users": users.astype(int),
            "requests_per_second": rps.round(2),
            "cpu_usage_percent": cpu.round(2),
            "memory_usage_gb": ram.round(3),
            "memory_usage_percent": (ram / ram_cap_gb * 100).round(2),
            "storage_used_gb": storage.round(3),
            "network_mbps": network.round(2),
            "database_size_gb": db_size.round(3),
            "cloud_cost_usd": cost.round(2),
        }
    )
    return df[DATASET_COLUMNS]


def load_historical(path: str | Path | None = None, source: str = "auto") -> pd.DataFrame:
    """Load the historical dataset CSV with parsed timestamps.

    The file may hold synthetic rows, real Prometheus rows (Phase 1), or both,
    told apart by a `source` column (see ml/history_store.py). `source` picks
    what to return:

        "auto"        real data once history.min_real_days complete days exist, else synthetic
        "all"         every row            "synthetic" / "prometheus"   only those rows

    The result always has exactly DATASET_COLUMNS; the choice made is recorded in
    `df.attrs["data_source"]`.
    """
    from ml.history_store import read_history, select_training_data

    cfg = load_config()
    csv_path = Path(path) if path else resolve_path(cfg.get("history", {}).get("path", "data/historical_metrics.csv"))
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Generate it with: python -m ml.dataset_generator"
        )
    df = read_history(csv_path)
    missing = set(DATASET_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    min_days = int(cfg.get("history", {}).get("min_real_days", 30))
    chosen = select_training_data(df, source=source, min_real_days=min_days)
    label = chosen.attrs["data_source"]
    out = chosen[DATASET_COLUMNS].reset_index(drop=True)
    out.attrs["data_source"] = label
    return out


def summarize(df: pd.DataFrame, cfg: dict) -> str:
    infra = cfg["infrastructure"]
    last = df.tail(24 * 7)  # last week
    lines = [
        f"Rows: {len(df):,}   ({df['timestamp'].min():%Y-%m-%d} -> {df['timestamp'].max():%Y-%m-%d})",
        f"Users:    {df['users'].iloc[0]:,} -> {df['users'].iloc[-1]:,}",
        f"Last-week averages / peaks vs capacity:",
        f"  CPU      avg {last['cpu_usage_percent'].mean():5.1f}%   peak {last['cpu_usage_percent'].max():5.1f}%",
        f"  RAM      avg {last['memory_usage_gb'].mean():5.1f} GB  peak {last['memory_usage_gb'].max():5.1f} GB  (capacity {infra['ram_gb']} GB)",
        f"  Storage  now {df['storage_used_gb'].iloc[-1]:6.1f} GB (capacity {infra['storage_gb']} GB)",
        f"  Network  avg {last['network_mbps'].mean():5.0f} Mbps peak {last['network_mbps'].max():5.0f} Mbps (capacity {infra['network_mbps']} Mbps)",
        f"  Cost     ${df['cloud_cost_usd'].iloc[0]:,.0f} -> ${df['cloud_cost_usd'].iloc[-1]:,.0f} / month",
    ]
    return "\n".join(lines)


def main() -> None:
    cfg = load_config()
    d = cfg["dataset"]
    parser = argparse.ArgumentParser(description="Generate synthetic historical metrics")
    parser.add_argument("--days", type=int, default=d["days"])
    parser.add_argument("--seed", type=int, default=d["seed"])
    parser.add_argument("--out", default="data/historical_metrics.csv")
    args = parser.parse_args()

    df = generate_dataset(
        days=args.days,
        start_date=d["start_date"],
        start_users=d["start_users"],
        monthly_growth_pct=d["monthly_user_growth_pct"],
        seed=args.seed,
        ram_cap_gb=cfg["infrastructure"]["ram_gb"],
    )
    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {out}\n")
    print(summarize(df, cfg))


if __name__ == "__main__":
    main()
