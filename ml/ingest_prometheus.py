"""Pull real metrics from Prometheus into the historical dataset (Phase 1).

    Prometheus --(PromQL /api/v1/query_range)--> hourly rows
               --> data/historical_metrics.csv (source = "prometheus")
               --> ml.train / the API pick them up through load_historical()

Usage (from the project root):

    python -m ml.ingest_prometheus                    # everything since the last ingest (or last 24 h)
    python -m ml.ingest_prometheus --hours 72         # the last 72 complete hours
    python -m ml.ingest_prometheus --start 2026-12-01T00:00 --end 2026-12-03T00:00
    python -m ml.ingest_prometheus --dry-run          # fetch + show, write nothing
    python -m ml.ingest_prometheus --retrain          # ...then retrain the models on the new data

Rules
  * Only COMPLETE hours are written (the hour in progress is skipped), so it is safe to run
    from cron every hour; re-running over the same window just replaces those rows.
  * Timestamps are UTC (naive), matching the dataset's convention.
  * An hour is kept only if the host metrics and `users` have >= prometheus.min_hour_coverage
    of the samples expected for that hour. Missing request-rate becomes 0 (no traffic).
  * cloud_cost_usd is NOT measured by Prometheus. It is MODELLED from the measured storage,
    network and users with the same cost coefficients the synthetic generator uses
    (ml.dataset_generator.Coefficients). Treat it as an estimate, not a bill.
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Callable

import pandas as pd

from config import load_config
from ml.dataset_generator import DATASET_COLUMNS, Coefficients
from ml.history_store import PROMETHEUS, append_real_rows, history_path, last_real_timestamp

MAX_POINTS_PER_QUERY = 10_000        # Prometheus rejects > 11,000 points per series per query
# Columns that must be present for an hour to be usable (rps and db size can be repaired)
REQUIRED = ["users", "cpu_usage_percent", "memory_usage_gb", "memory_usage_percent",
            "storage_used_gb", "network_mbps"]


class PrometheusError(RuntimeError):
    pass


class PrometheusClient:
    """Minimal Prometheus HTTP API client (stdlib only)."""

    def __init__(self, base_url: str, timeout: float = 30.0, max_points: int = MAX_POINTS_PER_QUERY,
                 fetch: Callable[[str], dict] | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_points = max_points
        self._fetch = fetch or self._http_get

    def _http_get(self, url: str) -> dict:
        try:
            with urllib.request.urlopen(url, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise PrometheusError(f"Prometheus returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise PrometheusError(f"cannot reach Prometheus at {self.base_url}: {exc}") from exc

    def query_range(self, query: str, start: float, end: float, step: int) -> pd.Series:
        """Run a range query, split into chunks that respect Prometheus' point limit.

        Returns a float Series indexed by UTC-naive timestamps. The query must reduce to ONE
        series (use sum()/max()/avg()); several series raise an error rather than guess.
        """
        chunk_seconds = self.max_points * step
        values: dict[float, float] = {}
        t = start
        while t <= end:
            t_end = min(t + chunk_seconds - step, end)
            params = urllib.parse.urlencode({"query": query, "start": t, "end": t_end, "step": step})
            body = self._fetch(f"{self.base_url}/api/v1/query_range?{params}")
            if body.get("status") != "success":
                raise PrometheusError(f"query failed ({body.get('errorType')}): {body.get('error')}  [{query}]")
            result = body["data"]["result"]
            if len(result) > 1:
                raise PrometheusError(
                    f"query returned {len(result)} series, expected 1 - aggregate it with sum()/max(): {query}")
            for ts, raw in (result[0]["values"] if result else []):
                v = float(raw)
                if math.isfinite(v):
                    values[float(ts)] = v
            t = t_end + step
        if not values:
            return pd.Series(dtype=float)
        idx = pd.to_datetime(list(values.keys()), unit="s")
        return pd.Series(list(values.values()), index=idx, dtype=float).sort_index()


def build_queries(cfg: dict) -> dict[str, str]:
    """PromQL per dataset column for the configured preset (config: prometheus.*)."""
    p = cfg["prometheus"]
    preset = p.get("query_preset", "collector")
    if preset not in p["queries"] or preset == "app":
        raise ValueError(f"unknown prometheus.query_preset {preset!r}; use collector or node_exporter")
    queries = {**p["queries"]["app"], **p["queries"][preset]}
    absent = [c for c in DATASET_COLUMNS if c not in ("timestamp", "cloud_cost_usd") and c not in queries]
    if absent:
        raise ValueError(f"no PromQL configured for: {absent}")
    return queries


def model_cost(df: pd.DataFrame, c: Coefficients | None = None) -> pd.Series:
    """Estimated monthly run-rate cost (USD) from storage, network and users."""
    c = c or Coefficients()
    return (c.cost_base + c.cost_per_storage_gb * df["storage_used_gb"]
            + c.cost_per_mbps * df["network_mbps"] + c.cost_per_user * df["users"])


def to_hourly(series: dict[str, pd.Series], agg: dict[str, str], step: int,
              min_coverage: float) -> pd.DataFrame:
    """Collapse step-resolution series into one row per hour (columns = DATASET_COLUMNS)."""
    expected = 3600 / step
    cols, coverage = {}, {}
    for name, s in series.items():
        if s.empty:
            cols[name] = pd.Series(dtype=float)
            coverage[name] = pd.Series(dtype=float)
            continue
        grouped = s.resample("h")
        cols[name] = grouped.last() if agg.get(name, "mean") == "last" else grouped.mean()
        coverage[name] = grouped.count() / expected

    df = pd.DataFrame(cols)
    cov = pd.DataFrame(coverage)
    if df.empty:
        return pd.DataFrame(columns=DATASET_COLUMNS)

    # an hour is only trustworthy if every required metric was sampled for most of it
    ok = pd.Series(True, index=df.index)
    for name in REQUIRED:
        if name not in cov:
            return pd.DataFrame(columns=DATASET_COLUMNS)
        ok &= cov[name].reindex(df.index).fillna(0) >= min_coverage
    df = df[ok].copy()
    if df.empty:
        return pd.DataFrame(columns=DATASET_COLUMNS)

    df["requests_per_second"] = df["requests_per_second"].fillna(0.0)     # no samples = no traffic
    df["database_size_gb"] = df["database_size_gb"].ffill().bfill()
    df = df.dropna(subset=["database_size_gb"])
    df["cloud_cost_usd"] = model_cost(df)

    df = df.rename_axis("timestamp").reset_index()
    df["users"] = df["users"].round().astype(int)
    for col, nd in [("requests_per_second", 2), ("cpu_usage_percent", 2), ("memory_usage_gb", 3),
                    ("memory_usage_percent", 2), ("storage_used_gb", 3), ("network_mbps", 2),
                    ("database_size_gb", 4), ("cloud_cost_usd", 2)]:
        df[col] = df[col].round(nd)
    return df[DATASET_COLUMNS]


def fetch_hourly(cfg: dict, start: pd.Timestamp, end: pd.Timestamp,
                 client: PrometheusClient | None = None) -> pd.DataFrame:
    """Fetch [start, end) (both on hour boundaries, UTC-naive) and return hourly rows."""
    p = cfg["prometheus"]
    step = int(p.get("step_seconds", 60))
    client = client or PrometheusClient(p["url"])
    to_epoch = lambda ts: ts.tz_localize("UTC").timestamp()      # noqa: E731
    t0, t1 = to_epoch(start), to_epoch(end) - step               # last sample of the last hour
    series = {col: client.query_range(q, t0, t1, step) for col, q in build_queries(cfg).items()}
    return to_hourly(series, p["aggregation"], step, float(p.get("min_hour_coverage", 0.5)))


def _parse_ts(text: str) -> pd.Timestamp:
    ts = pd.Timestamp(text)
    return ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo else ts


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Ingest Prometheus metrics into the historical dataset")
    parser.add_argument("--url", default=cfg["prometheus"]["url"], help="Prometheus base URL")
    parser.add_argument("--hours", type=int, help="ingest the last N complete hours")
    parser.add_argument("--start", help="UTC start, e.g. 2026-12-01T00:00 (rounded down to the hour)")
    parser.add_argument("--end", help="UTC end (exclusive, rounded down to the hour); default: now")
    parser.add_argument("--preset", choices=["collector", "node_exporter"], help="host-metrics source")
    parser.add_argument("--history", default=None, help="dataset CSV (default: history.path)")
    parser.add_argument("--dry-run", action="store_true", help="fetch and print, do not write")
    parser.add_argument("--retrain", action="store_true", help="retrain the models afterwards")
    args = parser.parse_args()

    cfg["prometheus"]["url"] = args.url
    if args.preset:
        cfg["prometheus"]["query_preset"] = args.preset
    path = args.history or history_path(cfg)

    now = pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)
    end = (_parse_ts(args.end) if args.end else now).floor("h")
    if args.start:
        start = _parse_ts(args.start).floor("h")
    elif args.hours:
        start = end - pd.Timedelta(hours=args.hours)
    else:
        last = last_real_timestamp(path)
        start = (last + pd.Timedelta(hours=1)) if last is not None else end - pd.Timedelta(hours=24)
    if start >= end:
        print(f"Nothing to ingest: {start} >= {end} (no new complete hour yet).")
        return

    print(f"Querying {args.url}  {start:%Y-%m-%d %H:%M} -> {end:%Y-%m-%d %H:%M} UTC "
          f"(preset: {cfg['prometheus']['query_preset']})")
    try:
        hourly = fetch_hourly(cfg, start, end)
    except (PrometheusError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}")

    wanted = int((end - start) / pd.Timedelta(hours=1))
    print(f"Got {len(hourly)} usable hourly rows out of {wanted} hours requested.")
    if hourly.empty:
        raise SystemExit("No usable data. Are the collector and shop running, and is Prometheus scraping them "
                         "(check http://<prometheus>/targets)?")
    print(hourly.tail(5).to_string(index=False))
    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return

    stats = append_real_rows(hourly, path)
    print(f"\nHistorical dataset updated: {stats['path']}\n"
          f"  rows added {stats['rows_added']}, replaced {stats['rows_replaced']}, "
          f"total {stats['total_rows']}\n"
          f"  real ({PROMETHEUS}) rows {stats['real_rows']} = {stats['real_complete_days']} complete days "
          f"(models switch to real data at {cfg['history']['min_real_days']})")

    if args.retrain:
        import warnings
        from ml.forecaster import models_dir, train_from_config
        from ml.dataset_generator import load_historical
        warnings.filterwarnings("ignore")
        hist = load_historical(path)
        print(f"\nRetraining on: {hist.attrs['data_source']}")
        fc = train_from_config(cfg, hist)
        print(f"Saved -> {fc.save(models_dir(cfg))}")


if __name__ == "__main__":
    main()
