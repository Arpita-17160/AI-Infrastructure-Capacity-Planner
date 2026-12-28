"""Alert evaluation job: gathers current state from every source and syncs the alert store."""
from __future__ import annotations

import logging
import urllib.request
from typing import Any, Callable, Optional

import pandas as pd

from ml.history_store import PROMETHEUS, history_path, last_real_timestamp
from ops.alerts import (AlertManager, Candidate, capacity_alerts, dependency_alerts, ingest_alerts,
                        threshold_alerts)
from ops.health import _http_get, dependency_report
from ops.store import OpsStore, utcnow

log = logging.getLogger("capacity_planner.alerts")


def check_api(api_url: Optional[str], fetch: Callable = _http_get) -> list[Candidate]:
    """The API itself: unreachable or reporting `degraded` raises a critical alert."""
    if not api_url:
        return []
    try:
        code, _ = fetch(api_url.rstrip("/") + "/health", 3.0)
        if code == 200:
            return []
        detail = f"GET /health returned HTTP {code}"
    except Exception as exc:                                          # noqa: BLE001
        detail = f"{type(exc).__name__}: {exc}"
    return [Candidate("dependency:api", "dependency", "critical", "Dependency down: API", detail, "api", {})]


def run_alert_evaluation(cfg: dict, store: OpsStore, service, fetch: Callable = _http_get,
                         api_url: Optional[str] = None, now: Optional[pd.Timestamp] = None) -> dict[str, Any]:
    """`service` is a PlannerService (models + history). Each category is synced independently, so one
    failing source cannot clear or raise alerts of another."""
    started = utcnow()
    am, out = AlertManager(store), {}

    def safe(category: str, build: Callable[[], list[Candidate]]) -> None:
        try:
            out[category] = am.sync(category, build())
        except Exception as exc:                                      # noqa: BLE001
            log.exception("alert rule %s failed", category)
            out[category] = {"error": f"{type(exc).__name__}: {exc}"}

    def thresholds():
        return threshold_alerts(service.metrics(include_live=False)) if service.ready else []

    def capacity():
        return capacity_alerts(service._read_persisted() or service.last_analysis, cfg)

    def dependencies():
        rep = dependency_report(cfg, service.ready, fetch)
        return dependency_alerts(rep) + check_api(api_url, fetch)

    def ingest():
        a = cfg["alerts"]
        last = None
        try:
            last = last_real_timestamp(history_path(cfg))
        except Exception:                                             # noqa: BLE001
            pass
        stale = None
        if last is not None:
            t = now if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
            stale = (t - last) / pd.Timedelta(hours=1)
        runs = store.runs("ingest", limit=1)
        err = (runs[0]["details"] or {}).get("error") if runs and runs[0]["status"] == "failed" else None
        return ingest_alerts(store.consecutive_failures("ingest"), int(a["ingest_failures_before_alert"]),
                             stale, float(a["stale_data_hours"]), err)

    safe("threshold", thresholds)
    safe("capacity", capacity)
    safe("dependency", dependencies)
    safe("ingest", ingest)
    # drift alerts are synced by the drift job itself, from the report it just stored
    summary = am.summary()
    store.add_run("alerts", started, "ok", f"{summary['active']} active alert(s), highest: {summary['highest']}", out)
    return {"changes": out, "summary": summary}
