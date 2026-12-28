"""Tests for Phases 2 (collector), 3 (dataset) and 5 (workload)."""
import time

import pytest

from config import load_config
from ml.dataset_generator import DATASET_COLUMNS, generate_dataset
from ml.workload import (
    FeatureInput,
    adoption_at,
    estimate_baseline_rps_per_user,
    predict_workload,
    project_users,
)
from monitoring.collector import MetricsSnapshot, SystemSampler, append_csv, path_size_gb


# ---------------------------------------------------------------- config
def test_config_has_required_sections():
    cfg = load_config()
    for section in ("infrastructure", "thresholds", "workload", "dataset", "monitoring"):
        assert section in cfg
    assert cfg["infrastructure"]["ram_gb"] == 16


# ------------------------------------------------------------- collector
def test_sampler_returns_sane_values():
    sampler = SystemSampler(simulate_rps=True)
    time.sleep(0.2)
    snap = sampler.sample()
    assert 0 <= snap.cpu_usage_percent <= 100
    assert 0 <= snap.memory_usage_percent <= 100
    assert snap.memory_usage_gb > 0
    assert snap.storage_used_gb > 0
    assert snap.network_in_mb >= 0 and snap.network_out_mb >= 0
    assert snap.requests_per_second > 0


def test_csv_append_writes_header_once(tmp_path):
    sampler = SystemSampler()
    csv_file = tmp_path / "live.csv"
    append_csv(sampler.sample(), csv_file)
    append_csv(sampler.sample(), csv_file)
    lines = csv_file.read_text().strip().splitlines()
    assert len(lines) == 3                      # header + 2 rows
    assert lines[0].split(",") == MetricsSnapshot.columns()


def test_path_size_gb(tmp_path):
    assert path_size_gb(None) == 0.0
    assert path_size_gb(tmp_path / "missing") == 0.0
    f = tmp_path / "db.bin"
    f.write_bytes(b"x" * 1024 * 1024)
    assert path_size_gb(f) == pytest.approx(1 / 1024, rel=1e-3)


# --------------------------------------------------------------- dataset
@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(days=120, seed=1)


def test_dataset_shape_and_columns(dataset):
    assert len(dataset) == 120 * 24
    assert list(dataset.columns) == DATASET_COLUMNS
    assert not dataset.isna().any().any()


def test_dataset_is_deterministic():
    a = generate_dataset(days=10, seed=5)
    b = generate_dataset(days=10, seed=5)
    assert a.equals(b)
    assert not a.equals(generate_dataset(days=10, seed=6))


def test_dataset_values_are_physical(dataset):
    assert dataset["cpu_usage_percent"].between(0, 100).all()
    assert (dataset["memory_usage_gb"] <= 16).all()
    assert (dataset["memory_usage_percent"] <= 100).all()
    assert (dataset["requests_per_second"] > 0).all()


def test_dataset_growth_and_monotonic_storage(dataset):
    assert dataset["users"].iloc[-1] > dataset["users"].iloc[0]
    assert dataset["storage_used_gb"].is_monotonic_increasing
    assert dataset["database_size_gb"].is_monotonic_increasing


def test_traffic_drives_cpu(dataset):
    assert dataset["requests_per_second"].corr(dataset["cpu_usage_percent"]) > 0.8


# -------------------------------------------------------------- workload
def test_project_users_matches_project_document():
    users = project_users(10_000, 10, 12)
    assert users[0] == 11_000       # month 1
    assert users[2] == 13_310       # month 3
    assert users[5] == 17_715       # month 6
    assert users[11] == 31_384      # month 12


def test_adoption_ramp():
    assert adoption_at(1, 0.3, 6) == pytest.approx(0.3)
    assert adoption_at(6, 0.3, 6) == 1.0
    assert adoption_at(12, 0.3, 6) == 1.0
    assert adoption_at(1, 0.3, 1) == 1.0
    values = [adoption_at(m, 0.3, 6) for m in range(1, 7)]
    assert values == sorted(values)


def test_baseline_estimate_uses_history_or_fallback(dataset):
    assert estimate_baseline_rps_per_user(None, 0.123) == 0.123
    est = estimate_baseline_rps_per_user(dataset, 0.123)
    assert est == pytest.approx(0.004, rel=0.15)   # generator uses 0.004


def _chat(**kw):
    base = dict(feature_name="Real-time Chat", user_growth_pct=10,
                requests_per_day=1000, current_users=10_000)
    base.update(kw)
    return FeatureInput(**base)


def test_workload_forecast_shape_and_monotonic(dataset):
    df = predict_workload(_chat(), load_config(), dataset)
    assert list(df["month"]) == list(range(1, 13))
    for col in ("users", "avg_rps", "peak_rps", "concurrent_users", "messages_per_day"):
        assert df[col].is_monotonic_increasing, col
    assert (df["peak_rps"] > df["avg_rps"]).all()


def test_more_requests_means_more_traffic(dataset):
    low = predict_workload(_chat(requests_per_day=100), load_config(), dataset)
    high = predict_workload(_chat(requests_per_day=2000), load_config(), dataset)
    assert (high["avg_rps"] > low["avg_rps"]).all()
    assert (high["baseline_rps"] == low["baseline_rps"]).all()


def test_explicit_messages_override_default(dataset):
    df = predict_workload(_chat(messages_per_day=50), load_config(), dataset)
    row = df.iloc[5]
    # active_users is rounded for display, so compare with a small tolerance
    expected = row["active_users"] * row["adoption"] * 50
    assert row["messages_per_day"] == pytest.approx(expected, rel=1e-3)


def test_total_scope_is_smaller_than_per_user_scope(dataset):
    per_user = predict_workload(_chat(), load_config(), dataset)
    total = predict_workload(_chat(requests_scope="total"), load_config(), dataset)
    assert (total["feature_rps"] < per_user["feature_rps"]).all()


@pytest.mark.parametrize(
    "bad",
    [
        dict(feature_name="  "),
        dict(current_users=0),
        dict(user_growth_pct=-100),
        dict(requests_per_day=-1),
        dict(requests_scope="weekly"),
    ],
)
def test_invalid_input_rejected(bad):
    with pytest.raises(ValueError):
        predict_workload(_chat(**bad), load_config(), None)


def test_effective_rps_uses_feature_request_weight(dataset):
    cfg = load_config()
    cfg["workload"]["feature_request_weight"] = 1.0
    full = predict_workload(_chat(), cfg, dataset)
    assert (full["effective_rps"] == full["avg_rps"]).all()      # default: no assumption

    cfg["workload"]["feature_request_weight"] = 0.5
    half = predict_workload(_chat(), cfg, dataset)
    expected = half["baseline_rps"] + 0.5 * half["feature_rps"]
    assert (half["effective_rps"] - expected).abs().max() < 0.02  # display rounding
    assert (half["effective_rps"] < full["effective_rps"]).all()
    assert (half["avg_rps"] == full["avg_rps"]).all()            # raw traffic unchanged
