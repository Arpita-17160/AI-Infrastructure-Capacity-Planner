"""Operations endpoints (Phase 4): alerts, drift history, pipeline runs, model versions, dependency health.

    GET  /alerts                      ?status=active|open|acknowledged|resolved &severity= &category= &limit=
    GET  /alerts/summary              counts of active alerts by severity
    POST /alerts/{id}/acknowledge     body {"by": "...", "note": "..."}   (the only write endpoint)
    GET  /drift/history               stored drift checks (newest first)
    GET  /pipeline/runs               ingest / drift / alerts / ml job history (?job=)
    GET  /models/versions             model registry (active, previous, rejected candidates)
    GET  /health/dependencies         models / Prometheus / Postgres (via exporter) / data dir
    GET  /capacity/projection         threshold-crossing dates, scale up/out advice, cost projection

Never returns credentials: config values are not echoed and Postgres is checked via Prometheus.
"""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from config import resolve_path
from ml.forecaster import models_dir
from ml.pipeline import to_jsonable
from ops.alerts import AlertManager
from ops.health import dependency_report
from ops.registry import ModelRegistry
from ops.store import OpsStore


class AckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    by: str = Field("operator", min_length=1, max_length=64)
    note: Optional[str] = Field(None, max_length=500)


def build_ops_router() -> APIRouter:
    router = APIRouter(tags=["operations"])

    def store(request: Request) -> OpsStore:
        cfg = request.app.state.service.cfg
        return OpsStore(resolve_path(cfg.get("ops", {}).get("db_path", "data/ops.db")))

    @router.get("/alerts")
    def alerts(request: Request,
               status: Optional[Literal["active", "open", "acknowledged", "resolved"]] = None,
               severity: Optional[Literal["critical", "high", "medium", "low"]] = None,
               category: Optional[str] = Query(None, max_length=40),
               limit: int = Query(100, ge=1, le=500)):
        return {"alerts": to_jsonable(AlertManager(store(request)).list(status, severity, category, limit))}

    @router.get("/alerts/summary")
    def alerts_summary(request: Request):
        return to_jsonable(AlertManager(store(request)).summary())

    @router.post("/alerts/{alert_id}/acknowledge")
    def acknowledge(alert_id: int, body: AckRequest, request: Request):
        try:
            return to_jsonable(AlertManager(store(request)).acknowledge(alert_id, body.by, body.note))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @router.get("/drift/history")
    def drift_history(request: Request, limit: int = Query(50, ge=1, le=500)):
        return {"history": to_jsonable(store(request).drift_history(limit))}

    @router.get("/pipeline/runs")
    def pipeline_runs(request: Request, job: Optional[Literal["ingest", "drift", "alerts", "ml"]] = None,
                      limit: int = Query(50, ge=1, le=500)):
        return {"runs": to_jsonable(store(request).runs(job, limit))}

    @router.get("/models/versions")
    def model_versions(request: Request):
        reg = ModelRegistry(models_dir(request.app.state.service.cfg))
        return to_jsonable({"active": reg.active, "previous": reg.previous, "versions": reg.list()})

    @router.get("/health/dependencies")
    def dependencies(request: Request):
        service = request.app.state.service
        return to_jsonable(dependency_report(service.cfg, service.ready))

    @router.get("/capacity/projection")
    def projection(request: Request, trend_days: int = Query(60, ge=7, le=365)):
        return to_jsonable(request.app.state.service.capacity_projection(trend_days))

    return router
