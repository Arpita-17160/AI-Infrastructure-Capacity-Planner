"""Sample-app settings, read from environment variables (12-factor style)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SQL_DIR = Path(__file__).resolve().parent / "sql"


@dataclass(frozen=True)
class Settings:
    database_url: str = "postgresql://shop:shop@localhost:5432/shop"
    pool_min_size: int = 2
    pool_max_size: int = 10
    # how often DB-derived gauges (users, orders, DB size) are refreshed
    gauge_refresh_seconds: float = 15.0
    seed_on_start: bool = True


def get_settings() -> Settings:
    return Settings(
        database_url=os.getenv("DATABASE_URL", Settings.database_url),
        pool_min_size=int(os.getenv("DB_POOL_MIN", Settings.pool_min_size)),
        pool_max_size=int(os.getenv("DB_POOL_MAX", Settings.pool_max_size)),
        gauge_refresh_seconds=float(os.getenv("GAUGE_REFRESH_SECONDS", Settings.gauge_refresh_seconds)),
        seed_on_start=os.getenv("SEED_ON_START", "1").lower() not in ("0", "false", "no"),
    )
