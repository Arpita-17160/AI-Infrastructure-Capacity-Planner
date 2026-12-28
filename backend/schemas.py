"""API schemas (Phase 10): the contract between the backend and the dashboard."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# ------------------------------------------------------------------ request
class ForecastRequest(BaseModel):
    """The 'New Feature Analysis' form.

    Unknown fields are rejected so a typo (e.g. `user_grwoth`) fails loudly
    instead of silently falling back to a default.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "feature_name": "Real-time Chat",
                "user_growth": 10,
                "requests_per_day": 1000,
                "current_users": 10000,
            }
        },
    )

    feature_name: str = Field(min_length=1, max_length=100, description="Name of the new feature")
    user_growth: float = Field(
        ge=-50, le=100, allow_inf_nan=False,
        description="Expected MONTHLY user growth in percent, compounding (10 = +10% per month)",
    )
    requests_per_day: float = Field(
        ge=0, le=1_000_000, allow_inf_nan=False,
        description="Requests/day the new feature generates (see requests_scope)",
    )
    current_users: Optional[int] = Field(
        default=None, gt=0, le=1_000_000_000,
        description="Users today. Defaults to the user count in the historical data.",
    )
    messages_per_day: Optional[float] = Field(
        default=None, ge=0, le=1_000_000, allow_inf_nan=False,
        description="Messages/day per active user (optional; estimated from requests if omitted)",
    )
    feature_type: str = Field(default="general", max_length=50, description="e.g. Communication")
    requests_scope: Literal["per_user", "total"] = Field(
        default="per_user",
        description="per_user: requests_per_day is per active user of the feature. "
                    "total: it is the feature-wide daily total.",
    )
    feature_request_weight: Optional[float] = Field(
        default=None, gt=0, le=10, allow_inf_nan=False,
        description="Resource cost of one new-feature request relative to an existing request "
                    "(1.0 = same, 0.3 = lighter). Defaults to the value in config.yaml.",
    )


# ----------------------------------------------------------------- response
class Summary(BaseModel):
    status: Literal["ok", "warning", "critical", "exceeded"]
    headline: str


class Bottleneck(BaseModel):
    resource: str
    key: str
    severity: Literal["warning", "critical", "exceeded"]
    month: int
    predicted: float
    capacity: float
    unit: str
    utilization_pct: float
    first_warning_month: Optional[int] = None
    first_critical_month: Optional[int] = None
    first_exceeded_month: Optional[int] = None
    message: str


class Recommendation(BaseModel):
    id: str
    priority: Literal["high", "medium", "low"]
    category: str
    action: str
    reason: str
    resource: Optional[str] = None
    deadline_month: Optional[int] = None
    start_by_month: Optional[int] = None


class ForecastResponse(BaseModel):
    generated_at: str
    feature: dict[str, Any]
    summary: Summary
    current_infrastructure: dict[str, Any]
    workload: list[dict[str, Any]]
    forecast: list[dict[str, Any]]
    capacity_timeline: list[dict[str, Any]]
    bottlenecks: list[Bottleneck]
    recommendations: list[Recommendation]
    models_used: dict[str, str]
    notes: list[str]
    assumptions: dict[str, Any]


class CapacityResponse(BaseModel):
    generated_at: str
    feature: dict[str, Any]
    summary: Summary
    current_infrastructure: dict[str, Any]
    capacity_timeline: list[dict[str, Any]]
    bottlenecks: list[Bottleneck]


class RecommendationsResponse(BaseModel):
    generated_at: str
    feature: dict[str, Any]
    summary: Summary
    recommendations: list[Recommendation]


class ResourceUsage(BaseModel):
    label: str
    unit: str
    usage: float
    capacity: float
    utilization_pct: float
    status: Literal["ok", "warning", "critical", "exceeded"]


class MetricsResponse(BaseModel):
    as_of: str
    source: str
    users: float
    avg_rps: float
    monthly_cost_usd: float
    resources: dict[str, ResourceUsage]
    live_host: Optional[dict[str, Any]] = None


class ModelsResponse(BaseModel):
    trained_through: str
    best_model_per_target: dict[str, str]
    ranking: dict[str, list[str]]
    evaluation: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    model_loaded: bool
    trained_through: Optional[str] = None
    has_forecast: bool
    detail: Optional[str] = None
