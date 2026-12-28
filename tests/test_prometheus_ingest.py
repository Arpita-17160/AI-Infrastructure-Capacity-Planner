"""Phase 1 tests: Prometheus -> hourly rows -> historical dataset -> ML loaders.

No real Prometheus is needed: a fake serves the /api/v1/query_range contract.
"""
from __future__ import annotations

import json
import math
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd
import pytest

from config import load_config
from ml.dataset_generator import DATASET_COLUMNS, generate_dataset, load_historical
from ml.history_store import (SOURCE_COLUMN, append_real_rows, complete_days, last_real_timestamp,
                              read_history, select_training_data)
from ml.ingest_prometheus import (PrometheusClient, PrometheusError, build_queries, fetch_hourly,
                                  model_cost, to_hourly)
from ml.preprocessing import build_daily_dataset

T0 = pd.Timestamp("2026-12-01 00:00")


# ------------------------------------------------------------ fake Prometheus
def metric_value(column: str, t: float) -> float:
    """Deterministic 'real' signals as a function of epoch seconds."""
    hours = (t - T0.tz_localize("UTC").timestamp()) / 3600
    return {
        "users": 100 + 2 * hours,                       # grows 2 users / hour
        "requests_per_second": 5 + 0.1 * (hours % 24),
        "cpu_usage_percent": 20 + (hours % 24),
        "memory_usage_gb": 6 + 0.01 * hours,
        "memory_usage_percent": 40 + 0.05 * hours,
        "storage_used_gb": 200 + 0.1 * hours,
        "network_mbps": 50 + (hours % 24),
        "database_size_gb": 0.5 + 0.001 * hours,
    }[column]


def make_fake(cfg, gaps=(), calls=None, multi_series=False, error=False):
    """Return a `fetch(url)` that answers query_range like Prometheus would.

    gaps: [(from_epoch, to_epoch)] ranges with no samples (collector down).
    """
    by_query = {q: col for col, q in build_queries(cfg).items()}

    def fetch(url: str) -> dict:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if calls is not None:
            calls.append(qs)
        if error:
            return {"status": "error", "errorType": "bad_data", "error": "parse error"}
        col = by_query[qs["query"][0]]
        start, end, step = float(qs["start"][0]), float(qs["end"][0]), float(qs["step"][0])
        n_points = (end - start) / step + 1
        assert n_points <= 11_000, "Prometheus would reject this query"
        values = []
        t = start
        while t <= end:
            if not any(a <= t < b for a, b in gaps):
                values.append([t, f"{metric_value(col, t):.6f}"])
            t += step
        result = [{"metric": {}, "values": values}] if values else []
        if multi_series:
            result = result * 2
        return {"status": "success", "data": {"resultType": "matrix", "result": result}}

    return fetch


@pytest.fixture()
def cfg():
    return load_config()


def epoch(ts: pd.Timestamp) -> float:
    return ts.tz_localize("UTC").timestamp()


# ------------------------------------------------------------------ client
def test_query_range_splits_long_ranges_into_chunks(cfg):
    calls: list = []
    client = PrometheusClient("http://x", max_points=100, fetch=make_fake(cfg, calls=calls))
    s = client.query_range(build_queries(cfg)["cpu_usage_percent"], epoch(T0), epoch(T0) + 3600 * 5 - 60, 60)
    assert len(calls) > 1                                   # 300 points / 100 per chunk
    assert len(s) == 300 and s.index.is_unique and s.index.is_monotonic_increasing
    assert s.index[0] == T0


def test_query_range_rejects_multiple_series_and_api_errors(cfg):
    q = build_queries(cfg)["cpu_usage_percent"]
    with pytest.raises(PrometheusError, match="2 series"):
        PrometheusClient("http://x", fetch=make_fake(cfg, multi_series=True)).query_range(q, 0, 600, 60)
    with pytest.raises(PrometheusError, match="parse error"):
        PrometheusClient("http://x", fetch=make_fake(cfg, error=True)).query_range(q, 0, 600, 60)


def test_query_range_ignores_nan_and_inf():
    body = {"status": "success", "data": {"result": [{"values": [[0, "1"], [60, "NaN"], [120, "+Inf"], [180, "4"]]}]}}
    s = PrometheusClient("http://x", fetch=lambda url: body).query_range("q", 0, 180, 60)
    assert list(s.values) == [1.0, 4.0]


def test_http_error_is_reported_clearly():
    with pytest.raises(PrometheusError, match="cannot reach Prometheus"):
        PrometheusClient("http://127.0.0.1:1", timeout=1).query_range("q", 0, 60, 60)


def test_client_over_real_http(cfg):
    fake = make_fake(cfg)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = json.dumps(fake(f"http://h{self.path}")).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = PrometheusClient(f"http://127.0.0.1:{server.server_port}")
        hourly = fetch_hourly(cfg, T0, T0 + pd.Timedelta(hours=6), client)
        assert len(hourly) == 6
    finally:
        server.shutdown()


# ------------------------------------------------------------ hourly rows
def test_fetch_hourly_produces_dataset_rows(cfg):
    hourly = fetch_hourly(cfg, T0, T0 + pd.Timedelta(hours=48),
                          PrometheusClient("http://x", fetch=make_fake(cfg)))
    assert list(hourly.columns) == DATASET_COLUMNS
    assert len(hourly) == 48
    assert hourly["timestamp"].iloc[0] == T0 and hourly["timestamp"].iloc[-1] == T0 + pd.Timedelta(hours=47)
    # hour 0 mean of cpu = 20 + (0..59 min)/60 averaged -> about 20.5 (cpu rises 1/hour)
    assert hourly["cpu_usage_percent"].iloc[0] == pytest.approx(20.5, abs=0.05)
    assert hourly["users"].iloc[0] == 102 and hourly["users"].is_monotonic_increasing   # `last` value of the hour
    assert hourly["cloud_cost_usd"].gt(1000).all()
    assert not hourly.isna().any().any()


def test_hour_with_too_little_data_is_dropped(cfg):
    gap = (epoch(T0 + pd.Timedelta(hours=3)) + 600, epoch(T0 + pd.Timedelta(hours=4)))   # hour 3 loses 50 of 60 samples
    hourly = fetch_hourly(cfg, T0, T0 + pd.Timedelta(hours=6),
                          PrometheusClient("http://x", fetch=make_fake(cfg, gaps=[gap])))
    assert T0 + pd.Timedelta(hours=3) not in set(hourly["timestamp"])
    assert len(hourly) == 5


def test_no_traffic_hour_gets_zero_rps_not_dropped(cfg):
    fake = make_fake(cfg)
    by_query = {q: c for c, q in build_queries(cfg).items()}

    def no_rps(url):
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if by_query[qs["query"][0]] == "requests_per_second":
            return {"status": "success", "data": {"result": []}}
        return fake(url)

    hourly = fetch_hourly(cfg, T0, T0 + pd.Timedelta(hours=3), PrometheusClient("http://x", fetch=no_rps))
    assert len(hourly) == 3 and (hourly["requests_per_second"] == 0).all()


def test_missing_required_metric_gives_no_rows(cfg):
    series = {c: pd.Series(dtype=float) for c in build_queries(cfg)}
    assert to_hourly(series, cfg["prometheus"]["aggregation"], 60, 0.5).empty


def test_node_exporter_preset_covers_every_column(cfg):
    cfg["prometheus"]["query_preset"] = "node_exporter"
    assert {"cpu_usage_percent", "memory_usage_gb", "storage_used_gb", "network_mbps", "users"} <= set(build_queries(cfg))
    cfg["prometheus"]["query_preset"] = "bogus"
    with pytest.raises(ValueError):
        build_queries(cfg)


def test_model_cost_is_monotonic_in_storage():
    df = pd.DataFrame({"storage_used_gb": [100, 200], "network_mbps": [50, 50], "users": [10, 10]})
    c = model_cost(df)
    assert c.iloc[1] > c.iloc[0]


# ------------------------------------------------------------ the store
@pytest.fixture()
def hist_file(tmp_path):
    path = tmp_path / "historical_metrics.csv"
    generate_dataset(days=40, start_date="2026-06-01", seed=3).to_csv(path, index=False)   # old format: no source
    return path


def real_rows(cfg, hours, start=T0):
    return fetch_hourly(cfg, start, start + pd.Timedelta(hours=hours),
                        PrometheusClient("http://x", fetch=make_fake(cfg)))


def test_append_keeps_original_and_tags_sources(cfg, hist_file):
    original = hist_file.read_text()
    stats = append_real_rows(real_rows(cfg, 24), hist_file)
    assert (hist_file.parent / "historical_metrics.pre_phase1.csv").read_text() == original
    df = read_history(hist_file)
    assert list(df.columns) == DATASET_COLUMNS + [SOURCE_COLUMN]
    assert (df[SOURCE_COLUMN] == "synthetic").sum() == 40 * 24
    assert (df[SOURCE_COLUMN] == "prometheus").sum() == 24
    assert stats["rows_added"] == 24 and stats["rows_replaced"] == 0
    assert df["timestamp"].is_monotonic_increasing


def test_append_is_idempotent_and_newer_values_win(cfg, hist_file):
    rows = real_rows(cfg, 24)
    append_real_rows(rows, hist_file)
    changed = rows.copy()
    changed["cpu_usage_percent"] = 99.0
    stats = append_real_rows(changed, hist_file)
    df = read_history(hist_file)
    assert stats["rows_replaced"] == 24 and stats["rows_added"] == 0
    assert (df[SOURCE_COLUMN] == "prometheus").sum() == 24
    assert (df.loc[df[SOURCE_COLUMN] == "prometheus", "cpu_usage_percent"] == 99.0).all()
    assert not df["timestamp"].duplicated().any()


def test_append_creates_file_when_missing(cfg, tmp_path):
    stats = append_real_rows(real_rows(cfg, 5), tmp_path / "new" / "h.csv")
    assert stats["total_rows"] == 5
    assert last_real_timestamp(tmp_path / "new" / "h.csv") == T0 + pd.Timedelta(hours=4)


def test_append_rejects_bad_columns(hist_file):
    with pytest.raises(ValueError, match="missing columns"):
        append_real_rows(pd.DataFrame({"timestamp": [T0]}), hist_file)


# --------------------------------------------- selecting data for the models
def test_auto_uses_synthetic_until_enough_real_days(cfg, hist_file):
    append_real_rows(real_rows(cfg, 24 * 5), hist_file)                 # 5 real days, need 30
    df = load_historical(hist_file)
    assert len(df) == 40 * 24 and "not used yet" in df.attrs["data_source"]
    assert list(df.columns) == DATASET_COLUMNS
    assert complete_days(read_history(hist_file).query("source == 'prometheus'")) == 5


def test_auto_switches_to_real_data_when_enough(cfg, hist_file, monkeypatch):
    append_real_rows(real_rows(cfg, 24 * 5), hist_file)
    monkeypatch.setitem(cfg["history"], "min_real_days", 5)
    monkeypatch.setattr("ml.dataset_generator.load_config", lambda *a, **k: cfg)
    df = load_historical(hist_file)
    assert len(df) == 24 * 5 and df["timestamp"].min() == T0
    assert df.attrs["data_source"].startswith("prometheus (5 complete days")


def test_explicit_sources(cfg, hist_file):
    append_real_rows(real_rows(cfg, 24), hist_file)
    assert len(load_historical(hist_file, source="all")) == 40 * 24 + 24
    assert len(load_historical(hist_file, source="synthetic")) == 40 * 24
    assert len(load_historical(hist_file, source="prometheus")) == 24
    with pytest.raises(ValueError):
        load_historical(hist_file, source="nonsense")


def test_old_format_file_still_loads_unchanged(hist_file):
    df = load_historical(hist_file)
    assert len(df) == 40 * 24 and df.attrs["data_source"].startswith("synthetic")


def test_select_with_only_real_data_uses_it():
    df = real_df = pd.DataFrame({"timestamp": pd.date_range(T0, periods=24, freq="h"), "users": 1})
    df[SOURCE_COLUMN] = "prometheus"
    out = select_training_data(real_df, "auto", min_real_days=30)
    assert len(out) == 24 and "below the 30-day target" in out.attrs["data_source"]


# -------------------------------------------- real data flows into the models
def test_real_rows_build_a_valid_daily_training_table(cfg, hist_file):
    append_real_rows(real_rows(cfg, 24 * 6), hist_file)
    daily = build_daily_dataset(load_historical(hist_file, source="prometheus"))
    assert len(daily) == 5                                  # first day only feeds the storage diff
    assert daily["storage_delta_gb"].between(2.0, 2.8).all()        # 0.1 GB/h * 24
    assert daily["users"].is_monotonic_increasing and daily["avg_rps"].gt(0).all()


def test_storage_delta_is_per_day_across_a_collector_outage(cfg, hist_file):
    a = real_rows(cfg, 24 * 3)
    b = real_rows(cfg, 24 * 3, start=T0 + pd.Timedelta(days=5))     # days 3 and 4 missing
    append_real_rows(pd.concat([a, b]), hist_file)
    daily = build_daily_dataset(load_historical(hist_file, source="prometheus"))
    # without the fix the first day after the gap would show ~3x growth
    assert daily["storage_delta_gb"].between(2.0, 2.8).all()


def test_forecaster_trains_on_ingested_data(cfg, hist_file, monkeypatch):
    pytest.importorskip("xgboost")
    from ml.forecaster import ResourceForecaster
    append_real_rows(real_rows(cfg, 24 * 40), hist_file)
    daily = build_daily_dataset(load_historical(hist_file, source="prometheus"))
    fc = ResourceForecaster(candidate_models=["linear"], validation_fraction=0.3, seed=1).fit(daily)
    assert fc.current_state_["avg_rps"] > 0
