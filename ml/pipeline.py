"""End-to-end analysis pipeline.

    FeatureInput -> workload -> resource forecast -> capacity analysis
                 -> bottlenecks -> recommendations -> AnalysisResult

`run_full_analysis` is the single entry point used by the CLI (ml/analyze.py)
and, in Phase 10, by the FastAPI backend.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from config import load_config
from ml.dataset_generator import load_historical
from ml.forecaster import ResourceForecaster, models_dir, train_from_config
from ml.workload import FeatureInput, predict_workload
from recommendations.capacity import RESOURCES, CapacityAnalysis, analyze_capacity
from recommendations.engine import Recommendation, generate_recommendations, summarize


@dataclass
class AnalysisResult:
    feature: FeatureInput
    workload: pd.DataFrame
    forecast: pd.DataFrame
    capacity: CapacityAnalysis
    recommendations: list[Recommendation]
    summary: dict[str, Any]
    current_state: dict[str, float]
    assumptions: dict[str, Any]

    @property
    def bottlenecks(self) -> list[dict[str, Any]]:
        return self.capacity.bottlenecks()

    @property
    def models_used(self) -> dict[str, str]:
        return self.forecast.attrs.get("models_used", {})

    @property
    def notes(self) -> list[str]:
        return self.forecast.attrs.get("notes", [])

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dictionary (this is what the API returns)."""
        current = {
            key: {
                "label": r.label,
                "unit": r.unit,
                "capacity": r.capacity,
                "current_usage": round(r.current_amount, 2),
                "current_utilization_pct": round(r.current_util_pct, 1),
                "peak_utilization_pct": round(r.peak_util_pct, 1),
                "peak_month": r.peak_month,
                "current_status": r.current_status,
                "severity": r.severity,          # worst status within the forecast horizon
                "upgrade_steps": [asdict(s) for s in r.upgrade_steps],
            }
            for key, r in self.capacity.resources.items()
        }
        return to_jsonable(
            {
                "feature": asdict(self.feature),
                "summary": self.summary,
                "current_infrastructure": current,
                "workload": self.workload,
                "forecast": self.forecast,
                "capacity_timeline": self.capacity.timeline,
                "bottlenecks": self.bottlenecks,
                "recommendations": [r.to_dict() for r in self.recommendations],
                "models_used": self.models_used,
                "notes": self.notes,
                "assumptions": self.assumptions,
            }
        )


def to_jsonable(obj: Any) -> Any:
    """Recursively convert pandas/numpy values to plain JSON types (NaN/inf -> None)."""
    if isinstance(obj, pd.DataFrame):
        return to_jsonable(obj.to_dict(orient="records"))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if obj is pd.NaT:
        return None
    return obj


def get_forecaster(
    cfg: Optional[dict] = None,
    historical: Optional[pd.DataFrame] = None,
    retrain: bool = False,
) -> ResourceForecaster:
    """Load the saved forecaster, training (and saving) it first if it is missing."""
    cfg = cfg or load_config()
    path = models_dir(cfg) / "forecaster.joblib"
    if retrain or not path.exists():
        from ops.locks import file_lock
        with file_lock(models_dir(cfg) / ".train.lock"):
            if not retrain and path.exists():            # another process finished while we waited: use its model
                return ResourceForecaster.load(models_dir(cfg))
            fc = train_from_config(cfg, historical)
            fc.save(models_dir(cfg))
            return fc
    return ResourceForecaster.load(models_dir(cfg))


def run_full_analysis(
    feature: FeatureInput,
    cfg: Optional[dict] = None,
    forecaster: Optional[ResourceForecaster] = None,
    historical: Optional[pd.DataFrame] = None,
) -> AnalysisResult:
    cfg = cfg or load_config()
    if historical is None:
        try:
            historical = load_historical()
        except FileNotFoundError:
            historical = None          # workload falls back to configured baseline traffic
    fc = forecaster or get_forecaster(cfg, historical)

    workload = predict_workload(feature, cfg, historical)
    forecast = fc.forecast(workload, current_users=feature.current_users)
    capacity = analyze_capacity(forecast, fc.current_state_, cfg)

    current_rps = fc.current_state_["avg_rps"]
    context = {
        "feature_name": feature.feature_name,
        "traffic_growth_factor": (
            float(workload["effective_rps"].iloc[-1] / current_rps) if current_rps > 0 else None
        ),
    }
    recs = generate_recommendations(capacity, context, cfg)

    return AnalysisResult(
        feature=feature,
        workload=workload,
        forecast=forecast,
        capacity=capacity,
        recommendations=recs,
        summary=summarize(capacity),
        current_state=fc.current_state_,
        assumptions={
            "user_growth": "monthly, compounding",
            "requests_scope": feature.requests_scope,
            "feature_request_weight": cfg["workload"].get("feature_request_weight", 1.0),
            "forecast_is_demand_not_clipped": True,
            "traffic_growth_factor": context["traffic_growth_factor"],
            "data_source": (historical.attrs.get("data_source", "historical dataset")
                            if historical is not None else "none (fallback baseline traffic)"),
        },
    )
