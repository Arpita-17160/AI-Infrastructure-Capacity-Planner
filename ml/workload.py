"""Workload prediction (Phase 5).

Turns a feature description into the workload the infrastructure must carry:

    users -> active users -> requests -> RPS -> concurrent users -> messages

The output feeds the resource-forecasting models (Phase 6).

Assumptions (all configurable in config/config.yaml, section `workload`):
  * `user_growth_pct` is MONTHLY, compounding.
      10,000 users at 10% -> 11,000 (m1), 13,310 (m3), 31,384 (m12).
  * `requests_per_day` is what ONE ACTIVE USER of the new feature generates
    per day. (If you meant "total requests/day for the whole feature", divide
    by active users first - see FeatureInput.requests_scope.)
  * Adoption of the new feature ramps up linearly over `adoption_ramp_months`.
  * Baseline traffic per user is learned from the historical dataset.

Run from the project root:
    python -m ml.workload --feature "Real-time Chat" --growth 10 --requests 1000 --users 10000
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from config import load_config

SECONDS_PER_DAY = 86_400


@dataclass
class FeatureInput:
    """What the user types into the dashboard's 'New Feature Analysis' form."""

    feature_name: str
    user_growth_pct: float                 # expected MONTHLY user growth, in %
    requests_per_day: float                # see requests_scope
    current_users: int
    messages_per_day: Optional[float] = None   # per active user; optional
    feature_type: str = "general"
    requests_scope: str = "per_user"       # "per_user" or "total"

    def validate(self) -> None:
        if not self.feature_name.strip():
            raise ValueError("feature_name must not be empty")
        if self.current_users <= 0:
            raise ValueError("current_users must be > 0")
        if self.user_growth_pct <= -100:
            raise ValueError("user_growth_pct must be > -100")
        if self.requests_per_day < 0:
            raise ValueError("requests_per_day must be >= 0")
        if self.messages_per_day is not None and self.messages_per_day < 0:
            raise ValueError("messages_per_day must be >= 0")
        if self.requests_scope not in ("per_user", "total"):
            raise ValueError("requests_scope must be 'per_user' or 'total'")


def project_users(current_users: int, monthly_growth_pct: float, months: int) -> list[int]:
    """Compound monthly growth. Returns users at months 1..months (floored)."""
    rate = 1 + monthly_growth_pct / 100.0
    return [math.floor(current_users * rate**m + 1e-6) for m in range(1, months + 1)]


def adoption_at(month: int, initial: float, ramp_months: int) -> float:
    """Share of active users using the new feature in a given month (1-based)."""
    if ramp_months <= 1 or month >= ramp_months:
        return 1.0
    return initial + (1.0 - initial) * (month - 1) / (ramp_months - 1)


def estimate_baseline_rps_per_user(
    historical: Optional[pd.DataFrame], fallback: float, window_days: int = 30
) -> float:
    """Average requests/sec contributed per user, learned from recent history."""
    if historical is None or historical.empty:
        return fallback
    recent = historical.tail(window_days * 24)
    recent = recent[recent["users"] > 0]
    if recent.empty:
        return fallback
    return float((recent["requests_per_second"] / recent["users"]).mean())


def predict_workload(
    feature: FeatureInput,
    cfg: Optional[dict] = None,
    historical: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Predict monthly workload for months 1..forecast_months.

    Returns a DataFrame with columns:
        month, users, active_users, adoption, baseline_rps, feature_rps,
        avg_rps, effective_rps, peak_rps, concurrent_users, messages_per_day

    `effective_rps` = baseline_rps + feature_request_weight * feature_rps. It is
    the traffic figure the resource models use, because new-feature requests
    may cost more or less than a typical request.
    """
    feature.validate()
    cfg = cfg or load_config()
    w = cfg["workload"]
    months = int(w["forecast_months"])

    baseline_per_user = estimate_baseline_rps_per_user(
        historical, w["fallback_baseline_rps_per_user"]
    )
    users_by_month = project_users(feature.current_users, feature.user_growth_pct, months)

    # If the request volume was given as a feature-wide total, convert it to
    # a per-active-user figure using TODAY's active users.
    if feature.requests_scope == "total":
        active_now = feature.current_users * w["daily_active_ratio"]
        req_per_active_user = feature.requests_per_day / max(active_now, 1.0)
    else:
        req_per_active_user = feature.requests_per_day

    rows = []
    for month, users in enumerate(users_by_month, start=1):
        active = users * w["daily_active_ratio"]
        adoption = adoption_at(month, w["initial_adoption"], w["adoption_ramp_months"])

        feature_requests_day = active * adoption * req_per_active_user
        feature_rps = feature_requests_day / SECONDS_PER_DAY
        baseline_rps = users * baseline_per_user
        avg_rps = baseline_rps + feature_rps
        effective_rps = baseline_rps + w.get("feature_request_weight", 1.0) * feature_rps

        if feature.messages_per_day is not None:
            messages = active * adoption * feature.messages_per_day
        else:
            messages = feature_requests_day * w["default_messages_per_request"]

        rows.append(
            {
                "month": month,
                "users": users,
                "active_users": round(active),
                "adoption": round(adoption, 3),
                "baseline_rps": round(baseline_rps, 2),
                "feature_rps": round(feature_rps, 2),
                "avg_rps": round(avg_rps, 2),
                "effective_rps": round(effective_rps, 2),
                "peak_rps": round(avg_rps * w["peak_to_average_factor"], 2),
                "concurrent_users": round(active * w["peak_concurrency_ratio"]),
                "messages_per_day": round(messages),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict workload for a new feature")
    parser.add_argument("--feature", default="Real-time Chat")
    parser.add_argument("--growth", type=float, default=10.0, help="monthly user growth, %%")
    parser.add_argument("--requests", type=float, default=1000.0, help="requests/day")
    parser.add_argument("--users", type=int, default=10_000, help="current users")
    parser.add_argument("--messages", type=float, default=None, help="messages/day per active user")
    parser.add_argument("--scope", choices=["per_user", "total"], default="per_user")
    args = parser.parse_args()

    cfg = load_config()
    try:
        from ml.dataset_generator import load_historical

        hist = load_historical()
    except FileNotFoundError:
        hist = None
        print("(no historical dataset found - using fallback baseline traffic)\n")

    feature = FeatureInput(
        feature_name=args.feature,
        user_growth_pct=args.growth,
        requests_per_day=args.requests,
        current_users=args.users,
        messages_per_day=args.messages,
        requests_scope=args.scope,
    )
    df = predict_workload(feature, cfg, hist)
    print(f"Workload forecast: {feature.feature_name} "
          f"({args.growth}% monthly growth, {args.requests:g} req/day, {args.scope})\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
