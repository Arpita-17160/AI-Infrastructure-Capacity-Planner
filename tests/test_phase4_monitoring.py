"""Phase 4: drift history + honest validation flag, alert evaluation job, scheduler isolation."""
import warnings
from pathlib import Path

import pandas as pd
import pytest

from config import load_config
from backend.service import PlannerService
from ml.dataset_generator import DATASET_COLUMNS, generate_dataset
from ml.forecaster import ResourceForecaster
from ml.history_store import PROMETHEUS, SYNTHETIC
from ml.preprocessing import build_daily_dataset
from ops.alerts import AlertManager
from ops.drift_monitor import annotate_validation, run_drift_check
from ops.jobs import check_api, run_alert_evaluation
from ops.scheduler import intervals, run_once
from ops.store import OpsStore

warnings.filterwarnings("ignore")


@pytest.fixture
def cfg(tmp_path):
    c = load_config(use_env=False)
    c["forecasting"]["models_dir"] = str(tmp_path / "models")
    c["history"]["path"] = str(tmp_path / "hist.csv")
    return c


@pytest.fixture
def store(tmp_path):
    return OpsStore(tmp_path / "ops.db")


def write_history(path, synth_days, real_days=0, real_start="2026-01-01"):
    parts = []
    if synth_days:
        s = generate_dataset(days=synth_days, seed=1, start_date="2025-06-01"); s["source"] = SYNTHETIC; parts.append(s)
    if real_days:
        r = generate_dataset(days=real_days, seed=3, start_date=real_start); r["source"] = PROMETHEUS; parts.append(r)
    pd.concat(parts, ignore_index=True)[DATASET_COLUMNS + ["source"]].to_csv(path, index=False)


def trained(cfg, days=100):
    fc = ResourceForecaster(["linear"], seed=1).fit(build_daily_dataset(generate_dataset(days=days, seed=1, start_date="2025-06-01")))
    fc.save(cfg["forecasting"]["models_dir"])
    return fc


# ----------------------------------------------------------------- drift
def test_synthetic_only_is_insufficient_data_and_never_validated(cfg, store):
    write_history(cfg["history"]["path"], 100)
    fc = trained(cfg, 100)
    r = run_drift_check(cfg, store, fc)
    assert r["status"] == "insufficient_data"
    assert r["production_validated"] is False and r["data_is_real"] is False
    assert "NOT production validation" in r["validation_note"]
    assert store.drift_history(1)[0]["status"] == "insufficient_data"
    a = AlertManager(store).list("active", category="drift")
    assert len(a) == 1 and a[0]["severity"] == "low"            # blind monitoring is visible, but not alarming


def test_shipped_dataset_cannot_be_validated_for_production(cfg, store):
    cfg["history"]["path"] = "data/historical_metrics.csv"      # 8760 synthetic + 11 real hours
    r = run_drift_check(cfg, store, trained(cfg, 100))
    assert r["status"] == "insufficient_data" and r["production_validated"] is False
    assert r["data_source"].startswith("synthetic")             # 11 real hours are far below the 30-day target
    assert r.get("raw_status") in ("ok", "warning", "drift")    # the generated "new days" were scored, but not trusted
    assert any("synthetic" in x for x in r["reasons"])


def test_history_accumulates_and_reports_are_stored_in_full(cfg, store):
    write_history(cfg["history"]["path"], 100)
    fc = trained(cfg, 100)
    for _ in range(3):
        run_drift_check(cfg, store, fc)
    h = store.drift_history(10, full=True)
    assert len(h) == 3 and h[0]["report"]["validation_note"] and h[0]["id"] > h[1]["id"]
    assert len(AlertManager(store).list("active", category="drift")) == 1      # not 3: de-duplicated


def test_real_out_of_sample_data_is_the_only_way_to_get_validated(cfg, store):
    # model trained on 100 synthetic days, then 40 REAL-labelled days arrive after its training end
    syn = generate_dataset(days=140, seed=1, start_date="2025-06-01")
    fc = ResourceForecaster(["linear"], seed=1).fit(build_daily_dataset(syn.iloc[: 100 * 24]))
    tail = syn.iloc[100 * 24:].copy(); tail["source"] = PROMETHEUS
    head = syn.iloc[: 100 * 24].copy(); head["source"] = SYNTHETIC
    pd.concat([head, tail])[DATASET_COLUMNS + ["source"]].to_csv(cfg["history"]["path"], index=False)
    cfg["history"]["min_real_days"] = 30
    r = run_drift_check(cfg, store, fc)
    # auto selects REAL rows only (40 >= 30 days); the model's training days are then absent -> cannot compare
    assert r["data_source"].startswith("prometheus")
    assert r["status"] in ("insufficient_data", "ok", "warning", "drift")
    assert r["production_validated"] == (r["status"] != "insufficient_data" and not r["in_sample"])


def test_annotate_rules():
    base = {"status": "ok", "in_sample": False, "n_current_days": 10, "data_source": "prometheus (40 complete days)"}
    assert annotate_validation(dict(base), 7)["production_validated"] is True
    syn = annotate_validation({**base, "data_source": "synthetic (...)", "reasons": []}, 7)
    assert syn["production_validated"] is False and syn["status"] == "insufficient_data" and syn["raw_status"] == "ok"
    assert annotate_validation({**base, "status": "insufficient_data"}, 7)["production_validated"] is False
    assert annotate_validation({**base, "in_sample": True}, 7)["production_validated"] is False
    assert annotate_validation({**base, "n_current_days": 3}, 7)["production_validated"] is False


def test_drift_job_failure_is_reported_not_raised(cfg, store):
    r = run_drift_check(cfg, store)                              # no model, no history file
    assert r["status"] == "error" and store.runs("drift")[0]["status"] == "failed"


# --------------------------------------------------------- alert evaluation
@pytest.fixture
def service(cfg):
    h = generate_dataset(days=120, seed=1)
    fc = ResourceForecaster(["linear"], seed=1).fit(build_daily_dataset(h))
    s = PlannerService(cfg, forecaster=fc, historical=h, persist=False)
    s.startup()
    return s


def prom_ok(url, t):
    import json
    body = {"data": {"activeTargets": [{"labels": {"job": "postgres"}, "health": "up"}]}}
    return (200, b"ready") if url.endswith("/-/ready") else (200, json.dumps(body).encode())


def test_alert_evaluation_end_to_end_and_idempotent(cfg, store, service, tmp_path):
    cfg["history"]["path"] = "data/historical_metrics.csv"
    first = run_alert_evaluation(cfg, store, service, prom_ok, now=pd.Timestamp("2026-12-06 11:00"))
    again = run_alert_evaluation(cfg, store, service, prom_ok, now=pd.Timestamp("2026-12-06 11:00"))
    am = AlertManager(store)
    assert first["summary"]["active"] == again["summary"]["active"]          # identical run adds nothing
    assert all(a["occurrences"] >= 2 for a in am.list("active"))
    cats = {a["category"] for a in am.list("active")}
    assert "threshold" in cats or first["summary"]["active"] == 0            # RAM at ~78% on this data is a warning


def test_dependency_outage_raises_and_recovery_resolves(cfg, store, service):
    cfg["history"]["path"] = "data/historical_metrics.csv"
    def down(url, t): raise ConnectionRefusedError("refused")
    run_alert_evaluation(cfg, store, service, down)
    dep = AlertManager(store).list("active", category="dependency")
    assert {a["fingerprint"] for a in dep} >= {"dependency:prometheus"} and all(a["severity"] == "high" for a in dep if a["fingerprint"] == "dependency:prometheus")
    run_alert_evaluation(cfg, store, service, prom_ok)
    assert not [a for a in AlertManager(store).list("active", category="dependency") if a["fingerprint"] == "dependency:prometheus"]


def test_api_down_is_critical_and_unconfigured_api_is_ignored():
    def refused(url, t): raise ConnectionRefusedError("refused")
    assert check_api(None, refused) == []
    c = check_api("http://api:8080", refused)[0]
    assert c.severity == "critical" and c.fingerprint == "dependency:api"
    assert check_api("http://api:8080", lambda u, t: (200, b"{}")) == []
    assert check_api("http://api:8080", lambda u, t: (503, b""))[0].severity == "critical"


def test_stale_real_data_and_ingest_failures_alert(cfg, store, service):
    for _ in range(3):
        store.add_run("ingest", "t", "failed", "x", {"error": "cannot reach Prometheus"})
    cfg["history"]["path"] = "data/historical_metrics.csv"           # newest real hour: 2026-12-06 09:00
    run_alert_evaluation(cfg, store, service, prom_ok, now=pd.Timestamp("2026-12-06 20:00"))
    fps = {a["fingerprint"]: a for a in AlertManager(store).list("active", category="ingest")}
    assert fps["ingest:failing"]["severity"] == "high" and "cannot reach" in fps["ingest:failing"]["message"]
    assert fps["ingest:stale"]["severity"] == "medium"


def test_one_failing_rule_does_not_stop_the_others(cfg, store):
    class Broken:
        ready = True
        last_analysis = None
        def metrics(self, include_live=True): raise RuntimeError("boom")
        def _read_persisted(self): return None
    cfg["history"]["path"] = "data/historical_metrics.csv"
    out = run_alert_evaluation(cfg, store, Broken(), prom_ok, now=pd.Timestamp("2026-12-06 11:00"))["changes"]
    assert "error" in out["threshold"] and "created" in out["capacity"] and "created" in out["dependency"]


# ----------------------------------------------------------------- scheduler
def test_scheduler_isolates_a_crashing_job_and_intervals_come_from_config():
    calls = []
    jobs = {"a": lambda: (_ for _ in ()).throw(RuntimeError("x")), "b": lambda: calls.append("b") or {"status": "ok"}}
    res = run_once(jobs, ["a", "b"])
    assert res["a"]["status"] == "failed" and calls == ["b"]
    iv = intervals(load_config(use_env=False))
    assert iv == {"ingest": 900, "drift": 21600, "alerts": 300, "ml": 86400}
