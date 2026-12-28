"""Rule-based recommendation engine (Phase 9).

Turns a CapacityAnalysis into prioritised, explained actions such as
"Upgrade RAM from 16 to 32 GB before Month 7".

Every rule is a plain function  rule(analysis, ctx, cfg) -> list[Recommendation]
registered in RULES. To add a rule, write a function and append it there.

`ctx` carries facts that are not in the capacity analysis itself:
    traffic_growth_factor   effective RPS at the end of the horizon / RPS today
    feature_name            name of the feature being analysed (optional)

Priorities:
    high    a resource becomes critical or exceeds capacity within the horizon
    medium  a resource enters the warning zone, or growth patterns call for
            structural changes (caching, database work)
    low     good practice / follow-up
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

from recommendations.capacity import (
    RESOURCES,
    SEVERITY_RANK,
    CapacityAnalysis,
    ResourceAnalysis,
    _fmt,
)

PRIORITY_RANK = {"high": 0, "medium": 1, "low": 2}


@dataclass
class Recommendation:
    id: str                              # stable rule id, e.g. "scale_ram"
    priority: str                        # high | medium | low
    category: str                        # scaling | caching | optimization | planning
    action: str                          # what to do
    reason: str                          # why, with the numbers
    resource: Optional[str] = None       # cpu | ram | storage | network | None
    deadline_month: Optional[int] = None  # act BEFORE this month (0 = already due)
    start_by_month: Optional[int] = None  # begin work by this month (0 = now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


Rule = Callable[[CapacityAnalysis, dict, dict], list[Recommendation]]


# ------------------------------------------------------------------ helpers
def _at_least(r: ResourceAnalysis, level: str) -> bool:
    return SEVERITY_RANK[r.severity] >= SEVERITY_RANK[level]


def _timeline_value(a: CapacityAnalysis, column: str, month: int) -> float:
    return float(a.timeline.loc[a.timeline["month"] == month, column].iloc[0])


def storage_growth_pct(a: CapacityAnalysis) -> float:
    """Growth in storage over the whole horizon, in %."""
    first = _timeline_value(a, "storage_amount", 0)
    last = _timeline_value(a, "storage_amount", a.horizon_months)
    return (last - first) / first * 100 if first > 0 else 0.0


def _labels(keys: list[str]) -> str:
    """'CPU', 'CPU and Network', 'CPU, RAM and Network'."""
    names = [RESOURCES[k]["label"] for k in keys]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _reach(n: int) -> str:
    return "reaches" if n == 1 else "reach"


def _start_by(month: int, lead: int) -> int:
    return max(month - lead, 0)


# -------------------------------------------------------------------- rules
_SCALE_VERBS = {
    "cpu": "Add CPU capacity",
    "ram": "Upgrade RAM",
    "storage": "Expand storage",
    "network": "Increase network bandwidth",
}


def rule_scale_resource(a: CapacityAnalysis, ctx: dict, cfg: dict) -> list[Recommendation]:
    """CPU / RAM / storage / network: staged upgrade for critical or exceeded, heads-up for warning."""
    recs = []
    for key, r in a.resources.items():
        verb = _SCALE_VERBS[key]
        if r.upgrade_steps:
            first = r.upgrade_steps[0]
            stages = [
                f"{_fmt(s.to_capacity)} {r.unit} before Month {s.month}"
                if s.month > 0 else f"{_fmt(s.to_capacity)} {r.unit} immediately"
                for s in r.upgrade_steps if s.to_capacity > s.from_capacity
            ]
            beyond = any(s.beyond_largest_tier for s in r.upgrade_steps)

            if beyond:
                action = (f"{r.label} demand exceeds the largest standard size "
                          f"({_fmt(r.final_capacity)} {r.unit}): scale horizontally "
                          f"(add nodes / shard the workload) rather than upgrading one machine")
            else:
                action = (f"{verb} from {_fmt(first.from_capacity)} {r.unit} to "
                          + "; then to ".join(stages))

            reason = (
                f"Predicted {_fmt(first.predicted_at_month)} {r.unit} in Month {first.month} "
                f"= {first.utilization_before_pct:.1f}% of the {_fmt(first.from_capacity)} {r.unit} "
                f"available (critical above {r.critical_pct:.0f}%)."
            )
            if r.first_exceeded_month is not None:
                reason += f" Demand exceeds capacity from Month {r.first_exceeded_month}."
            recs.append(Recommendation(
                id=f"scale_{key}", priority="high", category="scaling", resource=key,
                action=action, reason=reason,
                deadline_month=first.month, start_by_month=_start_by(first.month, a.lead_time_months),
            ))
        elif r.severity == "warning":
            m = r.first_warning_month
            recs.append(Recommendation(
                id=f"watch_{key}", priority="medium", category="planning", resource=key,
                action=(f"Plan {r.label} capacity: it is already in the warning zone"
                        if m == 0 else f"Plan {r.label} capacity: it enters the warning zone in Month {m}"),
                reason=(f"Peak {r.peak_util_pct:.1f}% of {_fmt(r.capacity)} {r.unit} in Month {r.peak_month} "
                        f"(warning at {r.warning_pct:.0f}%, critical above {r.critical_pct:.0f}%). "
                        f"No upgrade is required within the horizon, but headroom is shrinking."),
                deadline_month=None,
            ))
    return recs


def rule_traffic_growth(a: CapacityAnalysis, ctx: dict, cfg: dict) -> list[Recommendation]:
    """Big traffic growth (or a compute/memory/network bottleneck) -> caching; plus load balancing."""
    trigger = cfg["recommendations"]["traffic_growth_factor_trigger"]
    factor = ctx.get("traffic_growth_factor")
    # RAM is deliberately NOT a trigger: a cache (e.g. Redis) itself consumes memory.
    pressured = [k for k in ("cpu", "network") if _at_least(a.resources[k], "critical")]
    grows = factor is not None and factor >= trigger

    recs = []
    if grows or pressured:
        parts = []
        if grows:
            parts.append(f"traffic is forecast to grow {factor:.1f}x over {a.horizon_months} months")
        if pressured:
            parts.append(f"{_labels(pressured)} {_reach(len(pressured))} critical levels")
        recs.append(Recommendation(
            id="add_caching", priority="medium", category="caching",
            action="Implement caching (e.g. Redis) for frequently read data and session/presence state",
            reason="Caching reduces database, CPU and network load: " + " and ".join(parts)
                   + ". Budget some RAM for the cache itself.",
        ))
    if grows and pressured:
        recs.append(Recommendation(
            id="add_load_balancing", priority="medium", category="scaling",
            action="Put a load balancer in front of multiple application instances",
            reason=(f"Traffic grows {factor:.1f}x and {_labels(pressured)} {_reach(len(pressured))} critical "
                    f"levels; spreading load across instances scales further than one bigger server."),
        ))
    return recs


def rule_memory_review(a: CapacityAnalysis, ctx: dict, cfg: dict) -> list[Recommendation]:
    r = a.resources["ram"]
    if not _at_least(r, "critical"):
        return []
    return [Recommendation(
        id="review_memory", priority="medium", category="optimization", resource="ram",
        action="Review application memory usage (leaks, connection pools, per-connection buffers, cache sizes)",
        reason=f"RAM is forecast to reach {r.peak_util_pct:.0f}% of capacity; "
               f"reducing waste can defer or shrink the upgrade.",
    )]


def rule_database_growth(a: CapacityAnalysis, ctx: dict, cfg: dict) -> list[Recommendation]:
    trigger = cfg["recommendations"]["storage_growth_pct_trigger"]
    growth = storage_growth_pct(a)
    if growth < trigger:
        return []
    return [Recommendation(
        id="review_database_growth", priority="medium", category="optimization", resource="storage",
        action="Review database growth: indexing, partitioning, and archiving or purging cold data",
        reason=f"Storage is forecast to grow {growth:.0f}% over {a.horizon_months} months "
               f"(review trigger: {trigger:.0f}%).",
    )]


def rule_compression(a: CapacityAnalysis, ctx: dict, cfg: dict) -> list[Recommendation]:
    hot = [k for k in ("storage", "network") if _at_least(a.resources[k], "warning")]
    if not hot:
        return []
    return [Recommendation(
        id="compress_data", priority="low", category="optimization", resource=hot[0],
        action="Compress stored data and API/websocket payloads (gzip/brotli, compact message formats)",
        reason=f"{_labels(hot)} {_reach(len(hot))} at least the warning level within the horizon; "
               f"compression relieves {'it' if len(hot) == 1 else 'both'} without new hardware.",
    )]


def rule_follow_up(a: CapacityAnalysis, ctx: dict, cfg: dict) -> list[Recommendation]:
    """Always end with a next step: re-check, or calibrate the forecast with real data."""
    if a.bottlenecks():
        return [Recommendation(
            id="recalibrate", priority="low", category="planning",
            action="Load-test the new feature and re-run this analysis with measured numbers",
            reason="Forecasts assume the new feature costs the same per request as existing traffic "
                   "and that history stays representative; real measurements tighten the dates.",
        )]
    return [Recommendation(
        id="no_action", priority="low", category="planning",
        action="No capacity action needed; re-run this analysis after collecting more usage data",
        reason=f"All resources stay below their warning thresholds for the next {a.horizon_months} months.",
    )]


RULES: list[Rule] = [
    rule_scale_resource,
    rule_traffic_growth,
    rule_memory_review,
    rule_database_growth,
    rule_compression,
    rule_follow_up,
]


# ---------------------------------------------------------------------- API
def generate_recommendations(
    analysis: CapacityAnalysis,
    context: Optional[dict] = None,
    cfg: Optional[dict] = None,
) -> list[Recommendation]:
    """Run every rule; return recommendations sorted by priority, then deadline."""
    from config import load_config

    cfg = cfg or load_config()
    ctx = context or {}
    recs: list[Recommendation] = []
    for rule in RULES:
        recs.extend(rule(analysis, ctx, cfg))
    return sorted(
        recs,
        key=lambda r: (PRIORITY_RANK[r.priority],
                       r.deadline_month if r.deadline_month is not None else 10**6,
                       r.id),
    )


def summarize(analysis: CapacityAnalysis) -> dict[str, Any]:
    """One-line status for dashboards: status + headline."""
    status = analysis.overall_severity
    bottlenecks = analysis.bottlenecks()
    if status == "ok":
        return {"status": "ok",
                "headline": f"Capacity OK: no resource reaches a warning level within {analysis.horizon_months} months"}
    top = bottlenecks[0]
    if status in ("critical", "exceeded"):
        return {"status": status, "headline": f"CAPACITY WARNING: {top['message']}"}
    return {"status": "warning", "headline": f"Capacity watch: {top['message']}"}
