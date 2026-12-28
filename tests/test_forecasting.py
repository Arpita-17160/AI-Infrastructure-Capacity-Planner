"""Tests for Phase 6: preprocessing, models, forecaster, backtest."""
import warnings

import numpy as np
import pandas as pd
import pytest

from config import load_config
from ml.dataset_generator import generate_dataset
from ml.forecaster import TARGET_SPECS, ResourceForecaster
from ml.models import (
    HybridModel,
    LinearModel,
    ProphetModel,
    StackingModel,
    XGBModel,
    make_model,
    mae,
    mape,
    rmse,
)
from ml.preprocessing import DAILY_COLUMNS, build_daily_dataset, chronological_split
from ml.workload import FeatureInput, predict_workload

warnings.filterwarnings("ignore")
ALL_MODELS = ["linear", "xgboost", "hybrid", "prophet", "stacking"]


@pytest.fixture(scope="module")
def hourly():
    return generate_dataset(days=200, seed=11)


@pytest.fixture(scope="module")
def daily(hourly):
    return build_daily_dataset(hourly)


@pytest.fixture(scope="module")
def forecaster(daily):
    return ResourceForecaster(ALL_MODELS, validation_fraction=0.3, seed=1).fit(daily)


def _workload(users0=10_000, growth=10, req=1000, weight=1.0):
    cfg = load_config()
    cfg["workload"]["feature_request_weight"] = weight
    feat = FeatureInput("Real-time Chat", growth, req, users0)
    return predict_workload(feat, cfg, None)


# --------------------------------------------------------- preprocessing
def test_daily_table_shape(hourly, daily):
    assert list(daily.columns) == DAILY_COLUMNS
    assert len(daily) == 199              # 200 days minus first (no diff available)
    assert not daily.isna().any().any()
    assert (daily["storage_delta_gb"] > 0).all()
    assert (daily["cpu_peak_percent"] >= 0).all()


def test_partial_days_are_dropped(hourly):
    trimmed = hourly.iloc[5:-7]           # partial first and last day
    d = build_daily_dataset(trimmed)
    full = build_daily_dataset(hourly)
    assert d["date"].min() > full["date"].min()
    assert d["date"].max() < full["date"].max()


def test_split_is_chronological_and_disjoint(daily):
    train, valid = chronological_split(daily, 0.25)
    assert train["date"].max() < valid["date"].min()
    assert len(train) + len(valid) == len(daily)
    with pytest.raises(ValueError):
        chronological_split(daily, 0.95)


# ---------------------------------------------------------------- models
def test_metric_functions():
    y, p = [10, 20, 30], [12, 18, 33]
    assert mae(y, p) == pytest.approx(7 / 3)
    assert rmse(y, p) == pytest.approx(np.sqrt((4 + 4 + 9) / 3))
    assert mape(y, p) == pytest.approx(np.mean([0.2, 0.1, 0.1]) * 100)


@pytest.mark.parametrize("name", ALL_MODELS)
def test_models_fit_and_predict(name):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": np.linspace(1, 100, 120)})
    y = pd.Series(3 * X["x"] + rng.normal(0, 1, 120))
    dates = pd.Series(pd.date_range("2026-01-01", periods=120))
    m = make_model(name).fit(X, y, dates)
    pred = m.predict(X, dates)
    assert pred.shape == (120,)
    assert rmse(y, pred) < 5


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        make_model("arima")


def test_prophet_requires_dates():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        ProphetModel().fit(X, pd.Series([1.0, 2.0, 3.0]), None)


def test_extrapolation_behaviour_matches_declared_flags():
    """Trees go flat outside the training range; trend-based models keep going."""
    X_train = pd.DataFrame({"x": np.linspace(0, 10, 200)})
    y_train = pd.Series(2 * X_train["x"])
    X_far = pd.DataFrame({"x": [30.0]})              # 3x beyond training range

    assert LinearModel().fit(X_train, y_train).predict(X_far)[0] == pytest.approx(60, rel=0.05)
    assert HybridModel().fit(X_train, y_train).predict(X_far)[0] == pytest.approx(60, rel=0.05)
    assert XGBModel().fit(X_train, y_train).predict(X_far)[0] < 25    # stuck near 20
    assert XGBModel.extrapolates is False
    assert LinearModel.extrapolates and HybridModel.extrapolates and ProphetModel.extrapolates
    assert StackingModel.extrapolates is False    # contains XGBoost as a base learner


# -------------------------------------------------------------- stacking
def _linear_series(n=150, noise=2.0, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": np.linspace(1, 100, n)})
    y = pd.Series(3 * X["x"] + rng.normal(0, noise, n))
    dates = pd.Series(pd.date_range("2026-01-01", periods=n))
    return X, y, dates


def test_stacking_requires_dates():
    X, y, _ = _linear_series()
    with pytest.raises(ValueError, match="dates"):
        StackingModel().fit(X, y, None)
    m = StackingModel().fit(X, y, pd.Series(pd.date_range("2026-01-01", periods=len(X))))
    with pytest.raises(ValueError, match="dates"):
        m.predict(X, None)


def test_stacking_rejects_too_little_data():
    X, y, dates = _linear_series(n=15)          # far too few rows for chronological CV
    with pytest.raises(ValueError, match="more history|coverage"):
        StackingModel(n_splits=5).fit(X, y, dates)


def test_stacking_refits_base_models_on_all_data_not_just_folds():
    """The base models used at prediction time must be fit on the FULL series,
    not left over from the last cross-validation fold (which only saw part of it)."""
    X, y, dates = _linear_series(n=150, noise=0.5)
    m = StackingModel(n_splits=5).fit(X, y, dates)
    for name in StackingModel.base_names:
        base = m.base_models[name]
        direct = make_model(name).fit(X, y, dates)
        np.testing.assert_allclose(base.predict(X, dates), direct.predict(X, dates), rtol=1e-6)


def test_stacking_out_of_fold_predictions_are_not_perfect_fits():
    """A meta-model trained on IN-sample (leaked) base predictions would fit almost exactly.
    Out-of-fold predictions should show the base models' genuine hold-out error instead."""
    X, y, dates = _linear_series(n=200, noise=8.0, seed=3)
    m = StackingModel(n_splits=5).fit(X, y, dates)
    pred = m.predict(X, dates)
    # with real (non-leaked) noise this large, a hold-out RMSE well under the noise
    # level would be suspicious; a leak-free fit tracks it, not beats it
    assert rmse(y, pred) > 4.0


def test_stacking_is_deterministic():
    X, y, dates = _linear_series(seed=7)
    a = StackingModel(seed=1).fit(X, y, dates).predict(X, dates)
    b = StackingModel(seed=1).fit(X, y, dates).predict(X, dates)
    np.testing.assert_array_equal(a, b)


def test_stacking_weights_are_recorded_and_finite():
    X, y, dates = _linear_series()
    m = StackingModel().fit(X, y, dates)
    assert set(m.weights_) == {"linear", "prophet", "xgboost", "intercept"}
    assert all(np.isfinite(v) for v in m.weights_.values())


def test_stacking_respects_configured_fold_count():
    X, y, dates = _linear_series(n=200)
    m = StackingModel(n_splits=3).fit(X, y, dates)
    assert m.n_splits == 3          # honoured (not silently overridden)


# ------------------------------------------------------------ forecaster
def test_evaluation_table_complete(forecaster):
    m = forecaster.metrics_
    assert set(m["target"]) == set(TARGET_SPECS)
    assert set(m["model"]) == set(ALL_MODELS)
    assert len(m) == len(TARGET_SPECS) * len(ALL_MODELS)
    assert (m["error"] == "").all()
    assert (m["rmse"] >= m["mae"] - 1e-9).all()      # RMSE >= MAE always


def test_ranking_sorted_by_validation_rmse(forecaster):
    for target, ranking in forecaster.ranking_.items():
        rmses = [
            forecaster.metrics_[(forecaster.metrics_.target == target) & (forecaster.metrics_.model == n)]["rmse"].iloc[0]
            for n in ranking
        ]
        assert rmses == sorted(rmses)


def test_forecast_output_shape_and_sanity(forecaster):
    out = forecaster.forecast(_workload(), current_users=10_000)
    assert list(out["month"]) == list(range(1, 13))
    assert not out.isna().any().any()
    for col in ("cpu_peak_percent", "ram_peak_gb", "network_peak_mbps", "cost_usd"):
        assert out[col].is_monotonic_increasing, col
    assert out["storage_gb"].is_monotonic_increasing
    assert out["storage_gb"].iloc[0] > forecaster.current_state_["storage_gb"] - 1
    assert set(out.attrs["models_used"]) == set(TARGET_SPECS)


def test_more_traffic_means_more_resources(forecaster):
    light = forecaster.forecast(_workload(req=100), current_users=10_000)
    heavy = forecaster.forecast(_workload(req=3000), current_users=10_000)
    assert (heavy["cpu_peak_percent"] > light["cpu_peak_percent"]).all()
    assert (heavy["network_peak_mbps"] > light["network_peak_mbps"]).all()


def test_lighter_feature_weight_lowers_cpu(forecaster):
    full = forecaster.forecast(_workload(weight=1.0), current_users=10_000)
    light = forecaster.forecast(_workload(weight=0.2), current_users=10_000)
    assert (light["cpu_peak_percent"] < full["cpu_peak_percent"]).all()


def test_non_extrapolating_model_skipped_out_of_range(forecaster):
    fc = forecaster
    original = dict(fc.ranking_)
    try:
        fc.ranking_["cpu_peak_percent"] = ["xgboost", "linear"]
        far = fc.forecast(_workload(), current_users=10_000)          # 3x beyond training
        assert far.attrs["models_used"]["cpu_peak_percent"] == "linear"
        assert any("xgboost" in n for n in far.attrs["notes"])

        tiny = _workload(users0=5_000, growth=0.5, req=1)             # inside training range
        near = fc.forecast(tiny, current_users=5_000)
        assert near.attrs["models_used"]["cpu_peak_percent"] == "xgboost"
    finally:
        fc.ranking_ = original


def test_stacking_also_skipped_out_of_range_like_xgboost(forecaster):
    """The extrapolation guard must not special-case xgboost by name - it must
    apply to ANY model with extrapolates=False, including the stacking ensemble."""
    fc = forecaster
    original = dict(fc.ranking_)
    try:
        fc.ranking_["ram_peak_gb"] = ["stacking", "prophet"]
        far = fc.forecast(_workload(), current_users=10_000)
        assert far.attrs["models_used"]["ram_peak_gb"] == "prophet"
        assert any("stacking" in n for n in far.attrs["notes"])
    finally:
        fc.ranking_ = original


def test_stacking_only_wins_when_it_actually_scores_best(forecaster):
    """Regression guard: stacking must be ranked by real validation RMSE, not
    always placed first just because it is the newest/most complex candidate."""
    ranks = {
        target: forecaster.ranking_[target].index("stacking")
        for target in TARGET_SPECS
    }
    assert not all(r == 0 for r in ranks.values()), (
        "stacking wins every single resource - suspicious; check it is scored fairly"
    )


def test_forecast_input_validation(forecaster, daily):
    with pytest.raises(ValueError):
        forecaster.forecast(pd.DataFrame({"month": [1], "users": [1]}))
    with pytest.raises(RuntimeError):
        ResourceForecaster(["linear"]).forecast(_workload())


def test_save_and_load_roundtrip(forecaster, tmp_path):
    forecaster.save(tmp_path)
    assert (tmp_path / "forecaster.joblib").exists()
    assert (tmp_path / "evaluation.csv").exists()
    assert (tmp_path / "training_summary.json").exists()
    loaded = ResourceForecaster.load(tmp_path)
    wl = _workload()
    a = forecaster.forecast(wl, current_users=10_000)
    b = loaded.forecast(wl, current_users=10_000)
    pd.testing.assert_frame_equal(a, b)


def test_load_missing_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="ml.train"):
        ResourceForecaster.load(tmp_path)


def test_failing_model_does_not_break_training(daily, monkeypatch):
    import ml.forecaster as F

    real = F.make_model

    class Boom:
        extrapolates = True

        def fit(self, *a, **k):
            raise RuntimeError("boom")

    monkeypatch.setattr(F, "make_model", lambda name, seed=42: Boom() if name == "hybrid" else real(name, seed))
    fc = ResourceForecaster(["linear", "hybrid"]).fit(daily)
    assert "hybrid" not in fc.ranking_["cpu_peak_percent"]
    assert fc.metrics_[fc.metrics_.model == "hybrid"]["error"].str.contains("boom").all()


# -------------------------------------------------------------- backtest
def test_backtest_forecasts_unseen_year_within_tolerance():
    """Train on year 1 only, forecast year 2 from its true workload, compare to actuals.

    Year-2 users go ~65% beyond anything seen in training, so this tests real
    extrapolation, storage accumulation and model selection together.
    """
    hourly = generate_dataset(days=730, seed=3)
    all_daily = build_daily_dataset(hourly)
    train = build_daily_dataset(hourly.iloc[: 365 * 24])
    fc = ResourceForecaster(ALL_MODELS).fit(train)

    future = all_daily[all_daily["date"] > train["date"].iloc[-1]].reset_index(drop=True)
    future["month"] = np.arange(len(future)) // 30 + 1
    actual = (
        future.groupby("month")
        .agg(users=("users", "mean"), effective_rps=("avg_rps", "mean"),
             cpu=("cpu_peak_percent", "mean"), ram=("ram_peak_gb", "mean"),
             net=("network_peak_mbps", "mean"), storage=("storage_gb", "last"),
             cost=("cost_usd", "mean"))
        .reset_index()
    )
    actual = actual[actual["month"] <= 12]
    assert actual["users"].max() > train["users"].max() * 1.5     # genuinely out of range

    pred = fc.forecast(
        actual[["month", "users", "effective_rps"]],
        current_users=train["users"].iloc[-1],
        current_storage_gb=train["storage_gb"].iloc[-1],
    )

    assert mape(actual["cpu"], pred["cpu_peak_percent"]) < 5
    assert mape(actual["net"], pred["network_peak_mbps"]) < 5
    assert mape(actual["storage"], pred["storage_gb"]) < 3
    assert mape(actual["cost"], pred["cost_usd"]) < 3

    # RAM in the data is capped at the 16 GB physical limit (usage saturates),
    # so compare only months where the server wasn't pinned at the cap; and
    # check the model reports DEMAND above the cap in the saturated months.
    free = actual["ram"] < 15.9
    assert mape(actual.loc[free, "ram"], pred.loc[free, "ram_peak_gb"]) < 5
    assert (pred.loc[~free, "ram_peak_gb"] >= 15.9).all()
