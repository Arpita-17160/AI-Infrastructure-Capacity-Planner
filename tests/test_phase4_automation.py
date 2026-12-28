"""Phase 4: automated ingestion, gated retraining/promotion, versioning and rollback.

Test data note: the 'real' rows in the ML-pipeline tests are generated rows LABELLED source=prometheus,
written to a temporary CSV, so the gating logic can be exercised. They never touch data/ and are not
presented as real observations anywhere.
"""
import copy
import hashlib
import shutil
import warnings
from pathlib import Path

import pandas as pd
import pytest

from config import load_config
from ml.dataset_generator import DATASET_COLUMNS, generate_dataset
from ml.forecaster import ResourceForecaster
from ml.history_store import PROMETHEUS, SYNTHETIC, read_history
from ml.ingest_prometheus import PrometheusError, build_queries
from ml.preprocessing import build_daily_dataset
from ops.ingest_job import run_ingest
from ops.ml_pipeline import evaluate_candidate, run_ml_cycle
from ops.registry import ModelRegistry
from ops.store import OpsStore

warnings.filterwarnings("ignore")
PROJECT_CSV = Path("data/historical_metrics.csv")
SHA = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()          # noqa: E731


@pytest.fixture
def cfg(tmp_path):
    c = load_config(use_env=False)
    c["forecasting"]["models_dir"] = str(tmp_path / "models")
    return c


@pytest.fixture
def store(tmp_path):
    return OpsStore(tmp_path / "ops.db")


# ======================================================================= ingestion
class FakeProm:
    """Answers every PromQL query with plausible hourly-complete data, or fails / omits metrics on demand."""

    def __init__(self, cfg, missing=(), error=None):
        self.col_by_query = {q: c for c, q in build_queries(cfg).items()}
        self.missing, self.error, self.calls = set(missing), error, 0

    def query_range(self, query, start, end, step):
        self.calls += 1
        if self.error:
            raise self.error
        col = self.col_by_query[query]
        if col in self.missing:
            return pd.Series(dtype=float)
        idx = pd.to_datetime([start + i * step for i in range(int((end - start) // step) + 1)], unit="s")
        base = {"users": 12000, "requests_per_second": 50, "cpu_usage_percent": 40, "memory_usage_gb": 8,
                "memory_usage_percent": 50, "storage_used_gb": 320, "network_mbps": 400, "database_size_gb": 90}[col]
        return pd.Series([base + (i % 7) for i in range(len(idx))], index=idx, dtype=float)


@pytest.fixture
def csv(tmp_path):
    p = tmp_path / "hist.csv"
    shutil.copy(PROJECT_CSV, p)
    return p


NOW = pd.Timestamp("2026-12-06 14:30")      # last stored real hour in the shipped CSV is 2026-12-06 09:00


def test_ingest_ok_dedupes_and_never_touches_synthetic_rows(cfg, store, csv):
    before = read_history(csv)
    synth_before = before[before.source == SYNTHETIC].reset_index(drop=True)
    r = run_ingest(cfg, store, NOW, FakeProm(cfg), csv)
    assert r["status"] == "ok" and r["hours_usable"] == r["hours_requested"] == 4      # 10:00..13:00
    after = read_history(csv)
    assert after["timestamp"].is_unique
    assert (after.source == PROMETHEUS).sum() == (before.source == PROMETHEUS).sum() + 4
    pd.testing.assert_frame_equal(after[after.source == SYNTHETIC].reset_index(drop=True), synth_before)
    again = run_ingest(cfg, store, NOW, FakeProm(cfg), csv)                           # nothing new yet
    assert again["status"] == "skipped" and read_history(csv)["timestamp"].is_unique
    later = run_ingest(cfg, store, NOW + pd.Timedelta(hours=2), FakeProm(cfg), csv)
    assert later["status"] == "ok" and later["rows_added"] == 2 and read_history(csv)["timestamp"].is_unique
    assert [x["status"] for x in store.runs("ingest")] == ["ok", "skipped", "ok"]


def test_prometheus_down_is_recorded_and_dataset_untouched(cfg, store, csv):
    h = csv.read_bytes()
    r = run_ingest(cfg, store, NOW, FakeProm(cfg, error=PrometheusError("cannot reach Prometheus at http://p:9090")), csv)
    assert r["status"] == "failed" and "cannot reach" in r["summary"]
    assert csv.read_bytes() == h and store.consecutive_failures("ingest") == 1
    run_ingest(cfg, store, NOW, FakeProm(cfg, error=PrometheusError("down")), csv)
    assert store.consecutive_failures("ingest") == 2
    assert run_ingest(cfg, store, NOW, FakeProm(cfg), csv)["status"] == "ok"
    assert store.consecutive_failures("ingest") == 0                                  # success resets the streak


def test_missing_metric_is_named_not_silently_zero_filled(cfg, store, csv):
    h = csv.read_bytes()
    r = run_ingest(cfg, store, NOW, FakeProm(cfg, missing={"cpu_usage_percent"}), csv)
    assert r["status"] == "failed" and r["empty_metrics"] == ["cpu_usage_percent"]
    assert "cpu_usage_percent" in r["summary"] and csv.read_bytes() == h
    # a missing REQUEST RATE is allowed by design (no traffic) - the hour is kept, rps = 0
    ok = run_ingest(cfg, store, NOW, FakeProm(cfg, missing={"requests_per_second"}), csv)
    assert ok["status"] == "ok" and "requests_per_second" in ok["empty_metrics"]
    assert read_history(csv).query("source=='prometheus'").tail(4)["requests_per_second"].eq(0).all()


def test_bad_config_and_unexpected_errors_are_failures_not_crashes(cfg, store, csv):
    bad = copy.deepcopy(cfg); bad["prometheus"]["query_preset"] = "nope"
    assert run_ingest(bad, store, NOW, FakeProm(cfg), csv)["status"] == "failed"
    class Boom:
        def query_range(self, *a): raise RuntimeError("surprise")
    assert run_ingest(cfg, store, NOW, Boom(), csv)["status"] == "failed"


def test_catch_up_is_capped_and_says_so(cfg, store, csv):
    cfg["automation"]["ingest"]["max_hours_per_run"] = 6
    r = run_ingest(cfg, store, pd.Timestamp("2026-12-09 00:00"), FakeProm(cfg), csv)
    assert r["status"] == "ok" and r["hours_requested"] == 6 and "catch-up limited" in r["summary"]


# =================================================================== ML pipeline
def trainer(cfg, hourly):
    return ResourceForecaster(["linear"], validation_fraction=0.3, seed=1).fit(build_daily_dataset(hourly))


def make_history(path, real_days, real_start="2026-01-01", seed=3, synthetic_days=40, total_days=72):
    """`real_days` of one consistent series: the first N days of the same `total_days`-day series,
    so a later call with more days EXTENDS the earlier data instead of replacing it with new noise."""
    syn = generate_dataset(days=synthetic_days, seed=1, start_date="2025-10-01")
    syn["source"] = SYNTHETIC
    parts = [syn]
    if real_days:
        real = generate_dataset(days=total_days, seed=seed, start_date=real_start).iloc[: real_days * 24].copy()
        real["source"] = PROMETHEUS
        parts.append(real)
    pd.concat(parts, ignore_index=True)[DATASET_COLUMNS + ["source"]].to_csv(path, index=False)


def test_insufficient_real_data_never_trains(cfg, store, tmp_path):
    hist = tmp_path / "h.csv"
    calls = []
    for real_days in (0, 5, 29):
        make_history(hist, real_days)
        r = run_ml_cycle(cfg, store, lambda c, h: calls.append(1), hist)
        assert r["status"] == "skipped" and "insufficient real data" in r["summary"]
    assert calls == []                                                   # the trainer was never even called
    assert not (Path(cfg["forecasting"]["models_dir"]) / "forecaster.joblib").exists()
    assert not (Path(cfg["forecasting"]["models_dir"]) / "versions").exists()


def test_shipped_dataset_has_too_little_real_data(cfg, store):
    r = run_ml_cycle(cfg, store, lambda c, h: pytest.fail("must not train"), PROJECT_CSV)
    assert r["status"] == "skipped" and r["real_complete_days"] == 0


def test_first_real_model_is_promoted_then_waits_for_new_data(cfg, store, tmp_path):
    hist = tmp_path / "h.csv"
    make_history(hist, 60)
    r = run_ml_cycle(cfg, store, trainer, hist)
    mdir = Path(cfg["forecasting"]["models_dir"])
    assert r["status"] == "ok" and r["promoted"] and (mdir / "forecaster.joblib").exists()
    reg = ModelRegistry(mdir)
    m = reg.manifest(reg.active)
    assert reg.active == "v0001" and m["status"] == "active" and m["data_source"].startswith(PROMETHEUS)
    assert all(t["skill"] > 0 for t in m["per_target"].values())
    again = run_ml_cycle(cfg, store, trainer, hist)                        # no new data
    assert again["status"] == "skipped" and "new complete real day" in again["summary"]
    assert len(reg.list()) == 1


def test_retrain_promotes_good_candidate_and_keeps_previous(cfg, store, tmp_path):
    hist = tmp_path / "h.csv"
    make_history(hist, 60)
    run_ml_cycle(cfg, store, trainer, hist)
    make_history(hist, 72)                                                 # 12 more real days
    r = run_ml_cycle(cfg, store, trainer, hist)
    reg = ModelRegistry(Path(cfg["forecasting"]["models_dir"]))
    assert r["status"] == "ok" and r["promoted"] and r["new_real_days"] >= 7
    assert (reg.active, reg.previous) == ("v0002", "v0001")
    assert (Path(cfg["forecasting"]["models_dir"]) / "versions" / "v0001" / "forecaster.joblib").exists()


class JunkForecaster(ResourceForecaster):
    """A 'bad retrain': CPU predictions are garbage."""

    def _pick(self, target, X, notes):
        name, model = super()._pick(target, X, notes)
        if target == "cpu_peak_percent":
            class Junk:
                extrapolates = True
                def predict(self, X, dates=None): return [9999.0] * len(X)
            return name, Junk()
        return name, model


def test_bad_candidate_is_rejected_and_active_model_is_byte_identical(cfg, store, tmp_path):
    hist = tmp_path / "h.csv"
    make_history(hist, 60)
    run_ml_cycle(cfg, store, trainer, hist)
    mdir = Path(cfg["forecasting"]["models_dir"])
    before = SHA(mdir / "forecaster.joblib")
    make_history(hist, 72)

    def bad_trainer(c, h):
        good = trainer(c, h)
        good.__class__ = JunkForecaster
        # make the candidate's *hold-out* look terrible too: the criteria read these scores
        good.metrics_.loc[good.metrics_.target == "cpu_peak_percent", "rmse"] = 1e6
        return good
    r = run_ml_cycle(cfg, store, bad_trainer, hist)
    reg = ModelRegistry(mdir)
    assert r["status"] == "ok" and r["promoted"] is False
    assert SHA(mdir / "forecaster.joblib") == before and reg.active == "v0001"
    rejected = reg.manifest("v0002")
    assert rejected["status"] == "rejected" and "cpu_peak_percent" in " ".join(rejected["decision"]["reasons"])


def test_candidate_worse_than_active_on_unseen_days_is_blocked(cfg):
    daily = build_daily_dataset(generate_dataset(days=120, seed=5))
    good = ResourceForecaster(["linear"], seed=1).fit(daily)
    holdout = daily.iloc[-30:]
    promo = cfg["automation"]["ml"]["promotion"]
    assert evaluate_candidate(good, good, holdout, promo)["promoted"] is True
    worse = copy.deepcopy(good)                              # same models, hold-out predictions pushed off by a lot
    m = worse.validation_predictions_["kind"] == "model"
    worse.validation_predictions_.loc[m, "predicted"] += worse.validation_predictions_.loc[m, "actual"].abs() * 0.5
    res = evaluate_candidate(worse, good, holdout, promo)
    assert res["promoted"] is False and any("worse" in r for r in res["reasons"])
    lax = {"min_skill": -100, "rmse_tolerance_pct": 10_000, "max_targets_worse": 5, "mean_rmse_ratio_max": 100}
    assert evaluate_candidate(worse, good, holdout, lax)["promoted"] is True


def test_comparison_uses_only_days_the_active_model_has_not_seen(cfg):
    daily = build_daily_dataset(generate_dataset(days=120, seed=5))
    good = ResourceForecaster(["linear"], seed=1).fit(daily)
    holdout = daily.iloc[-30:]
    promo = cfg["automation"]["ml"]["promotion"]
    res = evaluate_candidate(good, good, holdout, promo, incumbent_data_end=holdout["date"].iloc[-10] + pd.Timedelta(hours=5))
    assert {t["head_to_head_days"] for t in res["per_target"].values()} == {9}        # strictly after that day
    few = evaluate_candidate(good, good, holdout, promo, incumbent_data_end=holdout["date"].iloc[-4])
    assert few["promoted"] is False and "unseen" in few["reasons"][0]


def test_legacy_model_is_snapshotted_before_first_promotion_and_rollback_restores_it(cfg, store, tmp_path):
    mdir = Path(cfg["forecasting"]["models_dir"])
    hist = tmp_path / "h.csv"
    make_history(hist, 60)
    # an existing "trained before the registry" model, e.g. the user's synthetic-trained one
    legacy = trainer(cfg, generate_dataset(days=120, seed=9))
    legacy.save(mdir)
    legacy_sha = SHA(mdir / "forecaster.joblib")
    r = run_ml_cycle(cfg, store, trainer, hist)
    reg = ModelRegistry(mdir)
    assert r["promoted"] and reg.previous == "v0001" and reg.manifest("v0001")["origin"].startswith("legacy")
    assert SHA(mdir / "versions" / "v0001" / "forecaster.joblib") == legacy_sha          # legacy kept intact
    assert SHA(mdir / "forecaster.joblib") != legacy_sha
    assert reg.rollback() == "v0001" and SHA(mdir / "forecaster.joblib") == legacy_sha
    assert (reg.active, reg.previous) == ("v0001", "v0002")
    with pytest.raises(LookupError):
        ModelRegistry(tmp_path / "empty").rollback()


def test_prune_never_removes_active_or_previous(cfg, tmp_path):
    reg = ModelRegistry(tmp_path / "m")
    fc = trainer(cfg, generate_dataset(days=60, seed=2))
    ids = [reg.stage(fc, {"origin": "t"}) for _ in range(6)]
    reg.promote(ids[0]); reg.promote(ids[1])                                # previous = v1, active = v2
    gone = reg.prune(keep=2)
    left = {m["version"] for m in reg.list()}
    assert {ids[0], ids[1]} <= left and len(left) == 2 and set(gone) == set(ids[2:])


def test_training_failure_is_reported_not_raised(cfg, store, tmp_path):
    hist = tmp_path / "h.csv"
    make_history(hist, 60)
    def explode(c, h): raise RuntimeError("out of memory")
    r = run_ml_cycle(cfg, store, explode, hist)
    assert r["status"] == "failed" and "out of memory" in r["summary"]
    assert not (Path(cfg["forecasting"]["models_dir"]) / "forecaster.joblib").exists()
