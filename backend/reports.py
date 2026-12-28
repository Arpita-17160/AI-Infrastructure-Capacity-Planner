"""Read-only endpoints for the dashboard (Phase 3): ML reports and drift results.

Nothing here writes, trains or modifies anything. The report files are produced by the
existing CLI tools and are only read:

    python -m ml.train        -> models/evaluation.csv, models/training_summary.json
    python -m ml.evaluation   -> models/baseline_comparison.csv, actual_vs_predicted.csv,
                                 interval_coverage.csv, actual_vs_predicted.png

Drift has no saved report, so GET /reports/drift runs `ml.drift.detect_drift` on request
(read-only: it scores the already-loaded model on the stored history). If there are fewer
than `drift.min_days` complete days after the training date the status is reported as
`insufficient_data` - this endpoint never turns that into "ok".

    GET /reports/status               which report files exist
    GET /reports/training-summary     models/training_summary.json
    GET /reports/baselines            models/baseline_comparison.csv
    GET /reports/actual-vs-predicted  models/actual_vs_predicted.csv   (?target=...)
    GET /reports/interval-coverage    models/interval_coverage.csv
    GET /reports/drift                drift detection on the stored history
    GET /config                       capacity limits, thresholds and data source (from config.yaml / loaded history)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import APIRouter, Request

from config import resolve_path
from ml.forecaster import models_dir
from ml.pipeline import to_jsonable

log = logging.getLogger("capacity_planner")

REPORT_FILES = {
    "evaluation": "evaluation.csv",
    "training_summary": "training_summary.json",
    "baseline_comparison": "baseline_comparison.csv",
    "actual_vs_predicted": "actual_vs_predicted.csv",
    "interval_coverage": "interval_coverage.csv",
    "actual_vs_predicted_plot": "actual_vs_predicted.png",
}
EVALUATE_HINT = "Generate it with: python -m ml.evaluation (needs a model trained with python -m ml.train)"


def _dir(request: Request) -> Path:
    return models_dir(request.app.state.service.cfg)


def _read_csv(path: Path) -> Optional[list[dict[str, Any]]]:
    """Rows of a report CSV as JSON-safe dicts, or None if the file is missing/unreadable."""
    if not path.exists():
        return None
    try:
        return to_jsonable(pd.read_csv(path))
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        log.warning("Unreadable report %s: %s", path, exc)
        return None


def _csv_response(path: Path, name: str) -> dict[str, Any]:
    rows = _read_csv(path)
    if rows is None:
        return {"available": False, "file": name, "rows": [],
                "hint": EVALUATE_HINT, "modified": None}
    return {"available": True, "file": name, "rows": rows,
            "hint": None, "modified": _mtime(path)}


def _mtime(path: Path) -> str:
    return pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").isoformat(timespec="seconds")


def build_router() -> APIRouter:
    router = APIRouter(prefix="/reports", tags=["reports (read-only)"])

    @router.get("/status")
    def status(request: Request):
        """Which report files exist (and when they were written)."""
        d = _dir(request)
        files = {}
        for key, fname in REPORT_FILES.items():
            p = d / fname
            files[key] = {"file": fname, "exists": p.exists(),
                          "modified": _mtime(p) if p.exists() else None}
        return {"directory": str(d.name), "files": files}

    @router.get("/training-summary")
    def training_summary(request: Request):
        """models/training_summary.json (ranking, feature ranges, current state at training time)."""
        p = _dir(request) / REPORT_FILES["training_summary"]
        if not p.exists():
            return {"available": False, "file": p.name, "data": None,
                    "hint": "Generate it with: python -m ml.train", "modified": None}
        try:
            return {"available": True, "file": p.name, "data": to_jsonable(json.loads(p.read_text("utf-8"))),
                    "hint": None, "modified": _mtime(p)}
        except (OSError, ValueError) as exc:
            log.warning("Unreadable report %s: %s", p, exc)
            return {"available": False, "file": p.name, "data": None,
                    "hint": f"File is unreadable ({type(exc).__name__}); re-run python -m ml.train", "modified": None}

    @router.get("/baselines")
    def baselines(request: Request):
        """Every model vs the best naive baseline per resource (skill score)."""
        return _csv_response(_dir(request) / REPORT_FILES["baseline_comparison"], "baseline_comparison.csv")

    @router.get("/actual-vs-predicted")
    def actual_vs_predicted(request: Request, target: Optional[str] = None):
        """Hold-out actual vs predicted per day for the best model of each resource."""
        out = _csv_response(_dir(request) / REPORT_FILES["actual_vs_predicted"], "actual_vs_predicted.csv")
        if target and out["available"]:
            out["rows"] = [r for r in out["rows"] if r.get("target") == target]
        return out

    @router.get("/interval-coverage")
    def interval_coverage(request: Request):
        """Nominal vs empirical coverage of the prediction intervals on the hold-out."""
        return _csv_response(_dir(request) / REPORT_FILES["interval_coverage"], "interval_coverage.csv")

    @router.get("/drift")
    def drift(request: Request):
        """Drift detection of the deployed model on the stored history (computed on request).

        `status` is one of ok | warning | drift | insufficient_data. `insufficient_data` means
        there are not enough complete days after the training date to judge: it is NOT a pass.
        """
        service = request.app.state.service
        fc = service.forecaster
        if fc is None:
            return {"available": False, "reason": service.startup_error or "Forecasting models are not loaded",
                    "report": None, "data_readiness": None}

        from ml.dataset_generator import load_historical
        from ml.drift import detect_drift
        from ml.history_store import read_history
        from ml.preprocessing import build_daily_dataset

        cfg = service.cfg
        try:
            hourly = service.historical if service.historical is not None else load_historical()
            report = detect_drift(fc, build_daily_dataset(hourly)).to_dict()
        except FileNotFoundError as exc:
            return {"available": False, "reason": str(exc), "report": None, "data_readiness": None}
        except Exception as exc:                                  # noqa: BLE001 - reported to the UI
            log.exception("Drift check failed")
            return {"available": False, "reason": f"Drift check failed: {type(exc).__name__}: {exc}",
                    "report": None, "data_readiness": None}

        # How much real data exists, so the UI can say why drift cannot be judged yet.
        readiness: dict[str, Any] = {"data_source_in_use": hourly.attrs.get("data_source"),
                                     "min_real_days": int(cfg.get("history", {}).get("min_real_days", 30)),
                                     "real_rows": None, "synthetic_rows": None}
        try:
            full = read_history(resolve_path(cfg.get("history", {}).get("path", "data/historical_metrics.csv")))
            if "source" in full.columns:
                counts = full["source"].value_counts().to_dict()
                readiness["real_rows"] = int(counts.get("prometheus", 0))
                readiness["synthetic_rows"] = int(counts.get("synthetic", 0))
        except Exception as exc:                                  # noqa: BLE001 - informational only
            log.warning("Could not read history for drift readiness: %s", exc)
        readiness["trained_through"] = str(fc.last_date_.date())
        readiness["thresholds"] = to_jsonable(cfg.get("drift", {}))
        return {"available": True, "reason": None, "report": report, "data_readiness": to_jsonable(readiness)}

    return router


def build_config_router() -> APIRouter:
    """GET /config: the settings the dashboard needs to draw limits (read-only, no secrets)."""
    router = APIRouter(tags=["system"])

    @router.get("/config")
    def config(request: Request):
        """Configured capacity, bottleneck thresholds and which data the models were built on."""
        service = request.app.state.service
        cfg = service.cfg
        hist = service.historical
        return to_jsonable({
            "infrastructure": cfg["infrastructure"],
            "thresholds": cfg["thresholds"],
            "forecast_months": cfg["workload"].get("forecast_months", 12),
            "capacity_planning": {"lead_time_months": cfg["capacity_planning"].get("lead_time_months")},
            "interval_coverage": cfg["forecasting"].get("intervals", {}).get("coverage"),
            "history": {
                "data_source": hist.attrs.get("data_source") if hist is not None else None,
                "min_real_days": int(cfg.get("history", {}).get("min_real_days", 30)),
                "rows": int(len(hist)) if hist is not None else 0,
            },
        })

    return router
