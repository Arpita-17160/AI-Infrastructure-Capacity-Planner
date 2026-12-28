"""Service layer for the API (Phase 10).

Holds everything the routes need - loaded models, historical data, the most
recent analysis - and contains the request-handling logic, so routes stay thin
and this can be unit-tested without HTTP.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from backend.schemas import ForecastRequest
from config import load_config, resolve_path
from ml.dataset_generator import load_historical
from ml.forecaster import ResourceForecaster, models_dir
from ml.pipeline import get_forecaster, run_full_analysis, to_jsonable
from ml.workload import FeatureInput
from monitoring.collector import SystemSampler
from recommendations.capacity import RESOURCES, classify
from recommendations.projection import build_projection

log = logging.getLogger("capacity_planner")
API_VERSION = "0.10.0"


class NotReadyError(RuntimeError):
    """Models are not loaded (missing data, failed training, ...)."""


class NoAnalysisError(LookupError):
    """No /forecast has been run yet."""


class PlannerService:
    def __init__(
        self,
        cfg: Optional[dict] = None,
        forecaster: Optional[ResourceForecaster] = None,
        historical: Optional[pd.DataFrame] = None,
        persist: bool = True,
        bootstrap: bool = True,
    ) -> None:
        self.bootstrap = bootstrap                      # False: load models only, never train (automation container)
        self.cfg = cfg or load_config()
        self.forecaster = forecaster
        self.historical = historical
        self._injected = forecaster is not None         # tests / callers that pass a model: never hot-reload it
        self._loaded_mtime: Optional[float] = None
        self._last_reload_check = 0.0
        self.persist_path: Optional[Path] = (
            resolve_path(self.cfg["api"]["last_analysis_path"]) if persist else None
        )
        self.startup_error: Optional[str] = None
        self.last_analysis: Optional[dict[str, Any]] = None
        self._lock = threading.Lock()
        self._sampler: Optional[SystemSampler] = None

    # ------------------------------------------------------------ startup
    def startup(self) -> None:
        """Load data and models. Never raises: a failure leaves the API up in a 'degraded' state."""
        if self.forecaster is None:
            try:
                try:
                    self.historical = load_historical()
                except FileNotFoundError:
                    self.historical = None
                if self.bootstrap:
                    self.forecaster = get_forecaster(self.cfg, self.historical)
                else:
                    self.forecaster = ResourceForecaster.load(models_dir(self.cfg))
            except Exception as exc:                       # noqa: BLE001 - reported via /health
                self.startup_error = f"{type(exc).__name__}: {exc}"
                log.error("Model loading failed: %s", self.startup_error)
        self._loaded_mtime = self._model_mtime()
        self.last_analysis = self._read_persisted()
        mon = self.cfg["monitoring"]
        try:
            self._sampler = SystemSampler(storage_path=mon["storage_path"], database_path=mon["database_path"])
        except Exception as exc:                           # noqa: BLE001 - live metrics are optional
            log.warning("Live host sampler unavailable: %s", exc)

    @property
    def ready(self) -> bool:
        return self.forecaster is not None

    # ------------------------------------------------- model hot-reload (Phase 4)
    def _model_mtime(self) -> Optional[float]:
        p = models_dir(self.cfg) / "forecaster.joblib"
        return p.stat().st_mtime if p.exists() else None

    def _maybe_reload(self, min_interval: float = 5.0) -> None:
        """Pick up a model promoted by the automated ML pipeline (a different process) without a restart.
        A failed load keeps serving the model already in memory."""
        if self._injected or time.monotonic() - self._last_reload_check < min_interval:
            return
        self._last_reload_check = time.monotonic()
        current = self._model_mtime()
        if current is None or current == self._loaded_mtime:
            return
        with self._lock:
            self._loaded_mtime = current                    # even on failure: do not retry every request
            try:
                self.forecaster = ResourceForecaster.load(models_dir(self.cfg))
                self.startup_error = None
                log.info("Reloaded forecasting models (trained through %s)", self.forecaster.last_date_.date())
            except Exception as exc:                        # noqa: BLE001
                log.error("Model reload failed, keeping the loaded model: %s", exc)

    def _require_ready(self) -> ResourceForecaster:
        self._maybe_reload()
        if self.forecaster is None:
            raise NotReadyError(self.startup_error or "Forecasting models are not loaded")
        return self.forecaster

    # ------------------------------------------------------------- health
    def health(self) -> dict[str, Any]:
        self._maybe_reload()
        return {
            "status": "ok" if self.ready else "degraded",
            "version": API_VERSION,
            "model_loaded": self.ready,
            "trained_through": str(self.forecaster.last_date_.date()) if self.ready else None,
            "has_forecast": self.last_analysis is not None,
            "detail": None if self.ready else (self.startup_error or "Forecasting models are not loaded"),
        }

    # ----------------------------------------------------------- analysis
    def analyze(self, req: ForecastRequest) -> dict[str, Any]:
        fc = self._require_ready()

        cfg = copy.deepcopy(self.cfg)                      # per-request overrides must not leak
        if req.feature_request_weight is not None:
            cfg["workload"]["feature_request_weight"] = req.feature_request_weight

        users_defaulted = req.current_users is None
        users = round(fc.current_state_["users"]) if users_defaulted else req.current_users
        feature = FeatureInput(
            feature_name=req.feature_name,
            user_growth_pct=req.user_growth,
            requests_per_day=req.requests_per_day,
            current_users=users,
            messages_per_day=req.messages_per_day,
            feature_type=req.feature_type,
            requests_scope=req.requests_scope,
        )

        with self._lock:                                   # models are shared; keep predictions serial
            result = run_full_analysis(feature, cfg, forecaster=fc, historical=self.historical)
            payload = result.to_dict()
            payload["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            payload["assumptions"]["current_users_defaulted"] = users_defaulted
            self.last_analysis = payload
            self._write_persisted(payload)
        return payload

    def _latest(self) -> dict[str, Any]:
        if self.last_analysis is None:
            raise NoAnalysisError("No forecast has been run yet. Send POST /forecast first.")
        return self.last_analysis

    def capacity(self) -> dict[str, Any]:
        a = self._latest()
        return {k: a[k] for k in ("generated_at", "feature", "summary", "current_infrastructure",
                                  "capacity_timeline", "bottlenecks")}

    def recommendations(self, priority: Optional[str] = None) -> dict[str, Any]:
        a = self._latest()
        recs = a["recommendations"]
        if priority:
            recs = [r for r in recs if r["priority"] == priority]
        return {"generated_at": a["generated_at"], "feature": a["feature"],
                "summary": a["summary"], "recommendations": recs}

    # ------------------------------------------------------------ metrics
    def metrics(self, include_live: bool = True) -> dict[str, Any]:
        """Current usage vs configured capacity (planning basis), plus an optional live host sample."""
        fc = self._require_ready()
        state, infra, thr = fc.current_state_, self.cfg["infrastructure"], self.cfg["thresholds"]

        resources = {}
        for key, spec in RESOURCES.items():
            capacity = float(infra[spec["capacity_key"]])
            raw = float(state[spec["column"]])
            usage = raw / 100 * capacity if key == "cpu" else raw
            util = usage / capacity * 100
            resources[key] = {
                "label": spec["label"], "unit": spec["unit"],
                "usage": round(usage, 2), "capacity": capacity,
                "utilization_pct": round(util, 1),
                "status": classify(util, thr[key]["warning"], thr[key]["critical"]),
            }

        live = None
        if include_live and self._sampler is not None:
            with self._lock:
                live = asdict(self._sampler.sample())
        return to_jsonable({
            "as_of": str(fc.last_date_.date()),
            "source": "historical dataset: average of the last 30 daily peaks",
            "users": round(state["users"]),
            "avg_rps": round(state["avg_rps"], 2),
            "monthly_cost_usd": round(state["cost_usd"], 2),
            "resources": resources,
            "live_host": live,
        })

    # ------------------------------------------------------------- models
    def models(self) -> dict[str, Any]:
        fc = self._require_ready()
        return to_jsonable({
            "trained_through": str(fc.last_date_.date()),
            "best_model_per_target": {t: r[0] for t, r in fc.ranking_.items()},
            "ranking": fc.ranking_,
            "evaluation": fc.metrics_.round(4) if fc.metrics_ is not None else [],
        })

    # ----------------------------------------------- projections (Phase 4)
    def capacity_projection(self, trend_days: int = 60) -> dict[str, Any]:
        """Threshold-crossing dates, scale-up/out advice and cost for the latest forecast, plus the
        organic trend of the historical data. Read-only; 404 until a /forecast has been run."""
        analysis = self._latest()
        fc = self._require_ready()
        history = None
        if self.historical is not None and len(self.historical):
            daily = build_daily_dataset(self.historical).tail(trend_days)
            infra = self.cfg["infrastructure"]
            cap = {k: float(infra[spec["capacity_key"]]) for k, spec in RESOURCES.items()}
            usage = {"cpu": daily["cpu_peak_percent"] / 100 * cap["cpu"], "ram": daily["ram_peak_gb"],
                     "storage": daily["storage_gb"], "network": daily["network_peak_mbps"]}
            label = str(getattr(self.historical, "attrs", {}).get("data_source", "unknown"))
            history = {"source": label, "is_synthetic": label.startswith("synthetic"),
                       "dates": [str(d.date()) for d in daily["date"]],
                       "util_pct": {k: [float(v) / cap[k] * 100 for v in usage[k]] for k in cap}}
        return to_jsonable(build_projection(analysis, self.cfg, history,
                                            current_monthly_cost_usd=float(fc.current_state_["cost_usd"])))

    # -------------------------------------------------------- persistence
    def _read_persisted(self) -> Optional[dict[str, Any]]:
        if self.persist_path is None or not self.persist_path.exists():
            return None
        try:
            data = json.loads(self.persist_path.read_text(encoding="utf-8"))
            needed = {"generated_at", "feature", "summary", "current_infrastructure",
                      "capacity_timeline", "bottlenecks", "recommendations"}
            return data if needed <= set(data) else None
        except (OSError, ValueError) as exc:
            log.warning("Ignoring unreadable %s: %s", self.persist_path, exc)
            return None

    def _write_persisted(self, payload: dict[str, Any]) -> None:
        if self.persist_path is None:
            return
        try:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.persist_path.parent, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, allow_nan=False)
            os.chmod(tmp, 0o644)                           # mkstemp defaults to owner-only
            os.replace(tmp, self.persist_path)             # atomic: readers never see a half-written file
        except OSError as exc:                             # read-only disk etc. - keep serving from memory
            log.warning("Could not save last analysis: %s", exc)
