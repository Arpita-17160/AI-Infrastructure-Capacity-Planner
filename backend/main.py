"""FastAPI backend (Phase 10).

    python -m backend.main                       # http://127.0.0.1:8080  (docs at /docs)
    uvicorn backend.main:app --reload --port 8080

Endpoints:
    GET  /health           liveness + whether the models are loaded
    GET  /metrics          current infrastructure usage vs capacity
    POST /forecast         analyse a new feature: forecast + bottlenecks + recommendations
    GET  /capacity         capacity analysis of the most recent /forecast
    GET  /recommendations  recommendations of the most recent /forecast (?priority=high)
    GET  /models           forecasting-model comparison (validation errors)
    GET  /alerts, /pipeline/runs, /models/versions, /health/dependencies, /capacity/projection  (backend/ops_api.py)
    GET  /reports/*        read-only ML reports and drift results (see backend/reports.py)
"""
from __future__ import annotations

import logging
import warnings
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.schemas import (
    CapacityResponse,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    MetricsResponse,
    ModelsResponse,
    RecommendationsResponse,
)
from backend.logging_config import configure_logging
from backend.middleware import RateLimitMiddleware, RequestLogMiddleware
from backend.ops_api import build_ops_router
from backend.reports import build_config_router, build_router as build_reports_router
from backend.service import API_VERSION, NoAnalysisError, NotReadyError, PlannerService
from config import load_config

log = logging.getLogger("capacity_planner")

DESCRIPTION = """
Predicts how a **new feature** will load your infrastructure over the next 12 months,
detects bottlenecks, and recommends actions.

Typical flow: `POST /forecast` with the feature details, then read the result from the
response, or later from `GET /capacity` and `GET /recommendations`.
"""


def create_app(
    cfg: Optional[dict] = None,
    forecaster=None,
    historical=None,
    persist: bool = True,
) -> FastAPI:
    """App factory. Tests inject a small forecaster and set persist=False."""
    cfg = cfg or load_config()
    configure_logging(cfg)
    service = PlannerService(cfg, forecaster, historical, persist)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        warnings.filterwarnings("ignore")
        service.startup()
        if service.ready:
            log.info("Models ready (trained through %s)", service.forecaster.last_date_.date())
        yield

    app = FastAPI(title="AI Infrastructure Capacity Planner", version=API_VERSION,
                  description=DESCRIPTION, lifespan=lifespan)
    app.state.service = service

    rl = cfg["api"].get("rate_limit", {})
    if rl.get("enabled", True):
        app.add_middleware(RateLimitMiddleware, requests=int(rl.get("requests", 120)),
                           post_requests=int(rl.get("post_requests", 20)),
                           window_seconds=float(rl.get("window_seconds", 60)),
                           trust_proxy_headers=bool(rl.get("trust_proxy_headers", False)))
    app.add_middleware(RequestLogMiddleware)
    # CORS is added last = outermost, so 429 responses also carry CORS headers (else browsers hide them)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg["api"]["cors_origins"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        allow_credentials=False,
    )

    # ------------------------------------------------------ error mapping
    @app.exception_handler(RequestValidationError)
    async def _invalid_request(_req: Request, exc: RequestValidationError):
        # FastAPI's default handler echoes the offending input back, which crashes the
        # response encoder for values like NaN (not valid JSON). Return only where/what/why.
        detail = [
            {"loc": list(e.get("loc", ())), "msg": e.get("msg", "Invalid value"), "type": e.get("type", "value_error")}
            for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.exception_handler(NotReadyError)
    async def _not_ready(_req: Request, exc: NotReadyError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(NoAnalysisError)
    async def _no_analysis(_req: Request, exc: NoAnalysisError):
        return JSONResponse(status_code=404, content={"detail": str(exc.args[0])})

    @app.exception_handler(Exception)
    async def _unexpected(_req: Request, exc: Exception):
        log.exception("Unhandled error", exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    # ------------------------------------------------------------- routes
    @app.get("/", include_in_schema=False)
    def index():
        return {"name": "AI Infrastructure Capacity Planner", "version": API_VERSION, "docs": "/docs"}

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health():
        """Liveness check. `degraded` means the API is up but the forecasting models are not loaded."""
        return service.health()

    @app.get("/ready", tags=["system"])
    def ready():
        """Readiness: 200 only when the forecasting models are loaded, else 503 (used by Docker healthchecks)."""
        if not service.ready:
            return JSONResponse(status_code=503, content={"ready": False,
                                "detail": service.startup_error or "Forecasting models are not loaded yet"})
        return {"ready": True}

    @app.get("/metrics", response_model=MetricsResponse, tags=["infrastructure"])
    def metrics(include_live: bool = True):
        """Current usage vs configured capacity (from the historical data the models use).

        `live_host` is a sample of the machine running this API - useful in local demos;
        pass `include_live=false` to omit it.
        """
        return service.metrics(include_live)

    @app.post("/forecast", response_model=ForecastResponse, tags=["analysis"])
    def forecast(req: ForecastRequest):
        """Analyse a new feature: 12-month workload and resource forecast, capacity check,
        bottlenecks, and recommendations. The result is also stored for the GET endpoints."""
        return service.analyze(req)

    @app.get("/capacity", response_model=CapacityResponse, tags=["analysis"])
    def capacity():
        """Capacity analysis (timeline + bottlenecks) of the most recent `POST /forecast`."""
        return service.capacity()

    @app.get("/recommendations", response_model=RecommendationsResponse, tags=["analysis"])
    def recommendations(priority: Optional[Literal["high", "medium", "low"]] = None):
        """Recommendations of the most recent `POST /forecast`, optionally filtered by priority."""
        return service.recommendations(priority)

    @app.get("/models", response_model=ModelsResponse, tags=["system"])
    def models():
        """How each forecasting model scored on the hold-out data (lower error = better)."""
        return service.models()

    app.include_router(build_config_router())
    app.include_router(build_ops_router())         # alerts, drift history, pipeline runs, model versions (Phase 4)
    app.include_router(build_reports_router())     # read-only ML report / drift endpoints (Phase 3)

    return app


app = create_app()


def main() -> None:
    import uvicorn

    api = load_config()["api"]
    uvicorn.run(app, host=api["host"], port=api["port"])


if __name__ == "__main__":
    main()
