"""Tests for Phase 2: baselines, actual-vs-predicted, prediction intervals, drift detection.

Most tests use only the `linear` candidate so they run without xgboost / prophet installed;
the one test that exercises every candidate is skipped when those packages are missing.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from config import load_config
from ml.dataset_generator import generate_dataset
from ml.drift import DriftThresholds, detect_drift, psi
from ml.evaluation import (
    actual_vs_predicted,
    baseline_comparison,
    coverage_table,
    plot_actual_vs_predicted,
    write_reports,
)
from ml.forecaster import TARGET_SPECS, ResourceForecaster
from ml.models import LastValueBaseline, MeanBaseline, TimeTrendBaseline
from ml.preprocessing import build_daily_dataset
from ml.uncertainty import conformal_half_width, interval_coverage_check
from ml.workload import FeatureInput, predict_workload

warnings.filterwarnings("ignore")
TRAIN_DAYS = 300


@pytest.fixture(scope="module")
def hourly():
    return generate_dataset(days=450, seed=7)


@pytest.fixture(scope="module")
def daily(hourly):
    return build_daily_dataset(hourly)


@pytest.fixture(scope="module")
def fc(daily):
    return ResourceForecaster(["linear"], validation_fraction=0.3, seed=1).fit(daily.iloc[:TRAIN_DAYS])


def _workload(hourly, growth=10):
    return predict_workload(FeatureInput("Real-time Chat", growth, 1000, 10_000), load_config(), hourly)


# ------------------------------------------------------------- baselines
def test_baseline_models_predict_as_documented():
    X = pd.DataFrame({"a": range(10)})
    y = pd.Series(np.arange(10, dtype=float) * 2 + 5)
    dates = pd.Series(pd.date_range("2026-01-01", periods=10))
    assert np.allclose(LastValueBaseline().fit(X, y, dates).predict(X), 23.0)
    assert np.allclose(MeanBaseline().fit(X, y, dates).predict(X), y.mean())
    trend = TimeTrendBaseline().fit(X, y, dates)
    future = pd.Series(pd.date_range("2026-01-11", periods=3))
    assert np.allclose(trend.predict(pd.DataFrame({"a": [0, 0, 0]}), future), [25, 27, 29])   # extrapolates the line


def test_baselines_recorded_per_target_without_touching_model_metrics(fc):
    b = fc.baselines_
    assert set(b["target"]) == set(TARGET_SPECS)
    assert set(b["model"]) == {"baseline_last", "baseline_mean", "baseline_trend"}
    assert len(b) == len(TARGET_SPECS) * 3
    assert len(fc.metrics_) == len(TARGET_SPECS) * 1            # baselines are NOT mixed into the model table
    assert not any(n.startswith("baseline") for r in fc.ranking_.values() for n in r)   # never used to forecast


def test_baseline_comparison_skill_and_flag(fc):
    comp = baseline_comparison(fc)
    assert {"best_baseline", "baseline_rmse", "skill", "beats_baseline", "rank"} <= set(comp.columns)
    for _, r in comp.iterrows():
        assert r["skill"] == pytest.approx(1 - r["rmse"] / r["baseline_rmse"])
        assert r["beats_baseline"] == (r["rmse"] < r["baseline_rmse"])
        assert r["baseline_rmse"] == fc.baselines_[fc.baselines_.target == r["target"]]["rmse"].min()
    # on this workload-driven data the driver-based model must beat a time-only trend everywhere
    assert comp["beats_baseline"].all()


# ------------------------------------------------------ actual vs predicted
def test_actual_vs_predicted_is_the_holdout(fc, daily):
    avp = actual_vs_predicted(fc)
    train_n = int(TRAIN_DAYS * (1 - 0.3))
    holdout_dates = set(daily["date"].iloc[train_n:TRAIN_DAYS])
    assert set(avp["date"]) == holdout_dates                       # no training day leaks in
    assert set(avp["target"]) == set(TARGET_SPECS)
    assert np.allclose(avp["error"], avp["predicted"] - avp["actual"])
    assert avp["inside_interval"].dtype == bool
    # rmse of the table equals the rmse the ranking was based on
    for t, g in avp.groupby("target"):
        ref = fc.metrics_[(fc.metrics_.target == t) & (fc.metrics_.model == g["model"].iloc[0])]["rmse"].iloc[0]
        assert np.sqrt((g["error"] ** 2).mean()) == pytest.approx(ref)


def test_reports_and_plot_are_written(fc, tmp_path):
    files = write_reports(fc, tmp_path)
    for p in files.values():
        assert p.exists() and p.stat().st_size > 0
    assert pd.read_csv(files["actual_vs_predicted"]).shape[0] == len(actual_vs_predicted(fc))
    assert plot_actual_vs_predicted(fc, tmp_path / "x.png").exists()


# ------------------------------------------------------------- intervals
def test_conformal_half_width_known_values():
    err = np.arange(1, 101)                         # 1..100
    assert conformal_half_width(err, 0.9) == 91     # ceil(101*0.9)=91 -> 91st smallest
    assert conformal_half_width(err, 0.5) == 51
    assert conformal_half_width(err, 0.999) == 100  # capped at the largest score
    with pytest.raises(ValueError):
        conformal_half_width(err[:5], 0.9)
    with pytest.raises(ValueError):
        conformal_half_width(err, 1.2)


def test_conformal_coverage_matches_nominal_on_iid_errors():
    # the guarantee is MARGINAL (averaged over calibration sets); one set of 100 points can be off by a few %
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(300):
        hw = conformal_half_width(np.abs(rng.normal(size=100)), 0.9)
        covs.append((np.abs(rng.normal(size=2000)) <= hw).mean())
    assert 0.895 <= np.mean(covs) <= 0.915          # theory: 91/101 = 0.901 for the corrected quantile


def test_intervals_wider_for_higher_coverage(fc):
    cal = fc.calibration_
    for target, models in cal.half_widths.items():
        for name, by_level in models.items():
            hw = [by_level[c] for c in sorted(by_level)]
            assert hw == sorted(hw) and hw[0] < hw[-1]


def test_forecast_contains_ordered_intervals(fc, hourly):
    out = fc.forecast(_workload(hourly), current_users=10_000)
    assert not out.isna().any().any()
    for col in ("cpu_peak_percent", "ram_peak_gb", "network_peak_mbps", "storage_gb", "cost_usd"):
        assert (out[f"{col}_lower"] <= out[col] + 1e-9).all(), col
        assert (out[col] <= out[f"{col}_upper"] + 1e-9).all(), col
        assert (out[f"{col}_upper"] > out[f"{col}_lower"]).all(), col
    assert (out["cpu_peak_percent_lower"] >= 0).all()
    assert out["storage_gb_upper"].is_monotonic_increasing
    assert out.attrs["interval_coverage"] == 0.9


def test_intervals_widen_when_forecast_leaves_training_range(fc, hourly):
    out = fc.forecast(_workload(hourly, growth=10), current_users=10_000)
    width = out["cpu_peak_percent_upper"] - out["cpu_peak_percent_lower"]
    assert width.iloc[-1] > 3 * width.iloc[0]         # month 12 is ~3x the load seen in training

    flat = ResourceForecaster(["linear"], extrapolation_widening=0.0).fit(
        build_daily_dataset(hourly).iloc[:TRAIN_DAYS])
    out0 = flat.forecast(_workload(hourly), current_users=10_000)
    w0 = out0["cpu_peak_percent_upper"] - out0["cpu_peak_percent_lower"]
    assert np.ptp(w0) <= 0.2                          # disabled: constant width (up to 1-decimal rounding)


def test_old_model_file_without_calibration_still_forecasts(fc, hourly):
    import copy
    old = copy.deepcopy(fc)
    old.calibration_ = None
    out = old.forecast(_workload(hourly), current_users=10_000)
    assert "cpu_peak_percent_lower" not in out.columns
    assert any("predates Phase 2" in n for n in out.attrs["notes"])


def test_interval_coverage_check_reports_out_of_time_coverage(fc):
    cov = interval_coverage_check(fc.validation_predictions_, 0.9)
    assert set(cov["target"]) == set(TARGET_SPECS)
    assert (cov["n_test"] > 0).all() and cov["empirical"].between(0, 1).all()
    assert coverage_table(fc).shape[0] == len(TARGET_SPECS)       # best model per target only


# ----------------------------------------------------------------- drift
def test_psi_behaviour():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 2000)
    assert psi(a, rng.normal(0, 1, 2000)) < 0.05
    assert psi(a, rng.normal(1.5, 1, 2000)) > 0.25
    assert psi(np.ones(50), np.ones(20)) == 0.0
    assert psi(np.ones(50), np.full(20, 2.0)) == float("inf")


def test_no_performance_drift_when_process_continues(fc, daily):
    r = detect_drift(fc, daily)
    assert r.mode == "new_data" and not r.in_sample
    assert r.n_current_days == len(daily) - TRAIN_DAYS
    assert r.performance["cpu_peak_percent"]["status"] == "ok"
    assert r.performance["ram_peak_gb"]["status"] == "ok"
    assert r.status in ("ok", "warning")              # growth beyond training range may warn, never "drift" on CPU/RAM
    json_ready = r.to_dict()
    assert json_ready["status"] == r.status and isinstance(json_ready["reference_period"], list)


def test_injected_shift_is_flagged_as_drift(fc, daily):
    shifted = daily.copy()
    new = shifted["date"] > fc.last_date_
    shifted.loc[new, "cpu_peak_percent"] *= 1.5       # e.g. a release made every request costlier
    r = detect_drift(fc, shifted)
    assert r.status == "drift"
    cpu = r.performance["cpu_peak_percent"]
    assert cpu["status"] == "drift" and cpu["rmse_ratio"] > 2.5 and cpu["interval_coverage"] < 0.6
    assert r.performance["network_peak_mbps"]["status"] == "ok"      # untouched resource stays clean
    assert any("cpu_peak_percent" in x for x in r.reasons)
    assert "Retrain" in r.recommendation


def test_too_little_new_data_is_insufficient_not_drift(fc, daily):
    r = detect_drift(fc, daily.iloc[:TRAIN_DAYS + 3])
    assert r.status == "insufficient_data" and not r.performance and not r.data
    r0 = detect_drift(fc, daily.iloc[:TRAIN_DAYS])
    assert r0.status == "insufficient_data" and r0.current_period is None


def test_window_mode_and_in_sample_flag(fc, daily):
    inside = detect_drift(fc, daily.iloc[:TRAIN_DAYS], last_days=30)
    assert inside.mode == "window" and inside.in_sample
    assert any("optimistic" in x for x in inside.reasons)


def test_thresholds_come_from_config():
    th = DriftThresholds.from_config()
    assert (th.min_days, th.rmse_warning, th.rmse_drift) == (7, 1.5, 2.5)
    assert th.coverage_drift < th.coverage_warning


# ------------------------------------------- full candidate set (optional deps)
def test_all_candidates_still_work_with_phase2_additions(daily):
    pytest.importorskip("xgboost")
    pytest.importorskip("prophet")
    full = ResourceForecaster(["linear", "xgboost", "hybrid", "prophet", "stacking"], seed=1).fit(daily.iloc[:TRAIN_DAYS])
    assert len(full.metrics_) == len(TARGET_SPECS) * 5
    assert full.calibration_.has("cpu_peak_percent", full.ranking_["cpu_peak_percent"][0])
    assert baseline_comparison(full)["model"].nunique() == 5
