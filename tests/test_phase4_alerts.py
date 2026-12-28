"""Phase 4 alerting: de-duplication, severity mapping, acknowledgement, auto-resolve, history."""
import pytest

from config import load_config
from ops.alerts import (AlertManager, Candidate, capacity_alerts, dependency_alerts, drift_alerts,
                        ingest_alerts, threshold_alerts)
from ops.store import OpsStore

CFG = load_config(use_env=False)


@pytest.fixture
def am(tmp_path):
    return AlertManager(OpsStore(tmp_path / "ops.db"))


def cand(fp="threshold:cpu", sev="medium", cat="threshold", msg="m"):
    return Candidate(fp, cat, sev, "t", msg, "cpu")


def test_identical_alert_is_not_duplicated(am):
    ids = [am.raise_alert(cand())[0] for _ in range(5)]
    assert len(set(ids)) == 1
    a = am.get(ids[0])
    assert a["occurrences"] == 5 and a["status"] == "open"
    assert len(am.list()) == 1


def test_ack_then_escalation_reopens_but_same_severity_stays_acknowledged(am):
    i, _ = am.raise_alert(cand(sev="medium"))
    am.acknowledge(i, "alice", "looking into it")
    assert am.get(i)["status"] == "acknowledged" and am.get(i)["acknowledged_by"] == "alice"
    assert am.raise_alert(cand(sev="medium"))[1] == "updated" and am.get(i)["status"] == "acknowledged"
    _, outcome = am.raise_alert(cand(sev="critical"))
    a = am.get(i)
    assert outcome == "escalated" and a["status"] == "open" and a["severity"] == "critical"
    assert a["acknowledged_by"] is None                           # must be acknowledged again


def test_deescalation_updates_severity_without_reopening(am):
    i, _ = am.raise_alert(cand(sev="critical"))
    am.acknowledge(i)
    am.raise_alert(cand(sev="medium"))
    a = am.get(i)
    assert a["severity"] == "medium" and a["status"] == "acknowledged"


def test_sync_resolves_cleared_conditions_and_new_episode_is_new_row(am):
    am.sync("threshold", [cand("threshold:cpu"), cand("threshold:ram")])
    out = am.sync("threshold", [cand("threshold:ram")])
    assert len(out["resolved"]) == 1 and len(am.list("active")) == 1
    assert am.list("resolved")[0]["fingerprint"] == "threshold:cpu"
    am.sync("threshold", [cand("threshold:cpu"), cand("threshold:ram")])           # cpu comes back
    cpu = [a for a in am.list(limit=50) if a["fingerprint"] == "threshold:cpu"]
    assert len(cpu) == 2 and {a["status"] for a in cpu} == {"open", "resolved"}     # history keeps both episodes


def test_sync_only_touches_its_own_category(am):
    am.sync("drift", [cand("drift:model", cat="drift")])
    am.sync("threshold", [])
    assert len(am.list("active")) == 1


def test_ack_errors_and_resolved_alert_stays_resolved(am):
    with pytest.raises(LookupError):
        am.acknowledge(999)
    am.sync("threshold", [cand()])
    am.sync("threshold", [])
    r = am.list("resolved")[0]
    assert am.acknowledge(r["id"])["status"] == "resolved"


def test_invalid_severity_rejected(am):
    with pytest.raises(ValueError):
        am.raise_alert(cand(sev="urgent"))


def test_summary_and_ordering(am):
    am.raise_alert(cand("a", "low")); am.raise_alert(cand("b", "critical")); i, _ = am.raise_alert(cand("c", "high"))
    am.acknowledge(i)
    s = am.summary()
    assert s["active"] == 3 and s["unacknowledged"] == 2 and s["highest"] == "critical"
    assert s["by_severity"] == {"critical": 1, "high": 1, "medium": 0, "low": 1}
    assert [a["severity"] for a in am.list("active")] == ["critical", "high", "low"]


# ------------------------------------------------------------------ rules
def metrics(**statuses):
    res = {}
    for k, st in statuses.items():
        res[k] = {"label": k.upper(), "unit": "u", "usage": 9, "capacity": 10, "utilization_pct": 90.0, "status": st}
    return {"resources": res, "source": "historical", "as_of": "2026-08-31"}


def test_threshold_severity_mapping():
    c = {x.resource: x.severity for x in threshold_alerts(metrics(cpu="ok", ram="warning", storage="critical", network="exceeded"))}
    assert c == {"ram": "medium", "storage": "high", "network": "critical"}


def bottleneck(key, exceeded=None, critical=None, warning=1):
    return {"resource": key.upper(), "key": key, "severity": "exceeded", "month": 3, "predicted": 9, "capacity": 8,
            "unit": "u", "utilization_pct": 110, "first_warning_month": warning, "first_critical_month": critical,
            "first_exceeded_month": exceeded, "message": "msg"}


def test_capacity_alert_severity_depends_on_how_soon_and_says_it_is_a_projection():
    a = {"feature": {"feature_name": "Chat"}, "generated_at": "t", "bottlenecks": [
        bottleneck("cpu", exceeded=1, critical=1), bottleneck("ram", exceeded=3, critical=2),
        bottleneck("storage", exceeded=9, critical=6), bottleneck("network", critical=8)]}
    sev = {c.resource: c.severity for c in capacity_alerts(a, CFG)}
    assert sev == {"cpu": "critical", "ram": "high", "storage": "medium", "network": "low"}
    assert "not a measured shortage" in capacity_alerts(a, CFG)[0].message
    assert capacity_alerts(None, CFG) == []


def test_drift_alert_levels_and_insufficient_data_is_never_silent_or_healthy():
    assert drift_alerts({"status": "ok"}) == []
    assert drift_alerts({"status": "drift", "reasons": ["x"]})[0].severity == "high"
    assert drift_alerts({"status": "warning"})[0].severity == "medium"
    ins = drift_alerts({"status": "insufficient_data", "reasons": ["only 0 current days"]})[0]
    assert ins.severity == "low" and "cannot assess" in ins.title


def test_dependency_and_ingest_rules():
    rep = {"dependencies": [{"name": "models", "ok": False, "detail": "x"}, {"name": "prometheus", "ok": False, "detail": "y"},
                            {"name": "postgres (via exporter)", "ok": True}]}
    assert {c.fingerprint: c.severity for c in dependency_alerts(rep)} == {
        "dependency:models": "critical", "dependency:prometheus": "high"}
    assert ingest_alerts(2, 3, None, 6) == []
    assert ingest_alerts(3, 3, None, 6, "boom")[0].severity == "high"
    assert ingest_alerts(0, 3, 7.0, 6)[0].fingerprint == "ingest:stale"
    assert ingest_alerts(0, 3, 5.0, 6) == []
