"""Capacity analysis (Phase 7) and bottleneck detection (Phase 8).

Takes the resource forecast from Phase 6 and answers:

    Which resources run out, when, and what size upgrade fixes it?

Pure pandas/config logic - no ML - so it is fast and easy to test with
hand-written forecasts.

Status of a resource in a given month (utilisation = predicted / capacity):

    ok         below the warning threshold
    warning    at or above `warning`
    critical   above `critical`
    exceeded   above 100%: predicted DEMAND is more than the capacity you have

Thresholds come from config/config.yaml (`thresholds`), never from this code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from config import load_config, validate_thresholds

SEVERITIES = ["ok", "warning", "critical", "exceeded"]
SEVERITY_RANK = {s: i for i, s in enumerate(SEVERITIES)}

# resource key -> display label, unit, forecast column, capacity key, tier key
RESOURCES: dict[str, dict[str, str]] = {
    "cpu": dict(label="CPU", unit="cores", column="cpu_peak_percent",
                capacity_key="cpu_cores", tier_key="cpu_cores"),
    "ram": dict(label="RAM", unit="GB", column="ram_peak_gb",
                capacity_key="ram_gb", tier_key="ram_gb"),
    "storage": dict(label="Storage", unit="GB", column="storage_gb",
                    capacity_key="storage_gb", tier_key="storage_gb"),
    "network": dict(label="Network", unit="Mbps", column="network_peak_mbps",
                    capacity_key="network_mbps", tier_key="network_mbps"),
}


# --------------------------------------------------------------------- data
@dataclass
class UpgradeStep:
    """One upgrade in the staged plan."""

    month: int                      # first month the current capacity is no longer safe
    from_capacity: float
    to_capacity: float
    predicted_at_month: float
    utilization_before_pct: float
    beyond_largest_tier: bool = False   # even the biggest standard size is not enough


@dataclass
class ResourceAnalysis:
    resource: str
    label: str
    unit: str
    capacity: float
    warning_pct: float
    critical_pct: float
    current_amount: float
    current_util_pct: float
    peak_amount: float
    peak_util_pct: float
    peak_month: int
    first_warning_month: Optional[int]
    first_critical_month: Optional[int]
    first_exceeded_month: Optional[int]
    severity: str                       # worst status reached within the horizon (months 0..N)
    current_status: str = "ok"          # status TODAY (month 0)
    upgrade_steps: list[UpgradeStep] = field(default_factory=list)

    @property
    def final_capacity(self) -> float:
        """Capacity after all recommended upgrades."""
        return self.upgrade_steps[-1].to_capacity if self.upgrade_steps else self.capacity

    @property
    def onset_month(self) -> Optional[int]:
        """Month the resource first becomes a real problem (exceeded, else critical, else warning)."""
        for m in (self.first_exceeded_month, self.first_critical_month, self.first_warning_month):
            if m is not None:
                return m
        return None


@dataclass
class CapacityAnalysis:
    timeline: pd.DataFrame                       # month 0 (today) .. N with util % and status per resource
    resources: dict[str, ResourceAnalysis]
    horizon_months: int
    lead_time_months: int

    @property
    def overall_severity(self) -> str:
        return max((r.severity for r in self.resources.values()), key=SEVERITY_RANK.get, default="ok")

    def bottlenecks(self) -> list[dict[str, Any]]:
        """Resources that reach at least the warning level, earliest first, worst first on ties."""
        out = []
        for r in self.resources.values():
            if r.severity == "ok":
                continue
            month = r.onset_month
            row = self.timeline.loc[self.timeline["month"] == month].iloc[0]
            out.append(
                {
                    "resource": r.label,
                    "key": r.resource,
                    "severity": r.severity,
                    "month": int(month),
                    "predicted": round(float(row[f"{r.resource}_amount"]), 2),
                    "capacity": r.capacity,
                    "unit": r.unit,
                    "utilization_pct": round(float(row[f"{r.resource}_util_pct"]), 1),
                    "first_warning_month": r.first_warning_month,
                    "first_critical_month": r.first_critical_month,
                    "first_exceeded_month": r.first_exceeded_month,
                    "message": describe_bottleneck(r, float(row[f"{r.resource}_amount"]),
                                                   float(row[f"{r.resource}_util_pct"])),
                }
            )
        return sorted(out, key=lambda b: (-SEVERITY_RANK[b["severity"]], b["month"]))


# ------------------------------------------------------------------ helpers
def classify(util_pct: float, warning: float, critical: float) -> str:
    """Status for a utilisation percentage. Boundaries: >100 exceeded, >critical critical, >=warning warning."""
    if util_pct > 100:
        return "exceeded"
    if util_pct > critical:
        return "critical"
    if util_pct >= warning:
        return "warning"
    return "ok"


def next_tier(needed: float, current: float, tiers: list[float]) -> tuple[float, bool]:
    """Smallest tier that is >= needed and larger than current.

    Returns (tier, beyond_largest). If nothing is big enough, returns the
    largest tier (or current, if already there) with beyond_largest=True.
    """
    candidates = sorted(t for t in tiers if t >= needed and t > current)
    if candidates:
        return float(candidates[0]), False
    largest = float(max(tiers))
    return (largest if largest > current else float(current)), True


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x - round(x)) < 0.05 else f"{x:,.1f}"


def describe_bottleneck(r: ResourceAnalysis, amount: float, util_pct: float) -> str:
    unit = r.unit
    if r.severity == "exceeded":
        m = r.first_exceeded_month
        when = "already exceeds capacity today" if m == 0 else f"exceeds capacity in Month {m}"
        return (f"{r.label} {when}: {_fmt(amount)} {unit} predicted vs {_fmt(r.capacity)} {unit} available")
    if r.severity == "critical":
        m = r.first_critical_month
        when = "is already at a critical level today" if m == 0 else f"reaches a critical level in Month {m}"
        return f"{r.label} {when} ({util_pct:.1f}% of {_fmt(r.capacity)} {unit}, limit {r.critical_pct:.0f}%)"
    m = r.first_warning_month
    when = "is already in the warning zone today" if m == 0 else f"enters the warning zone in Month {m}"
    return f"{r.label} {when} ({util_pct:.1f}% of {_fmt(r.capacity)} {unit}, warning at {r.warning_pct:.0f}%)"


def _first_month(months: pd.Series, statuses: pd.Series, at_least: str) -> Optional[int]:
    hit = months[statuses.map(SEVERITY_RANK) >= SEVERITY_RANK[at_least]]
    return int(hit.iloc[0]) if len(hit) else None


def _plan_upgrades(
    months: list[int], amounts: list[float], capacity: float,
    warning: float, critical: float, tiers: list[float], resource: str,
) -> list[UpgradeStep]:
    """Greedy staged plan: upgrade the first month utilisation passes `critical`,
    sizing the new capacity so that month lands at or below the `warning` level."""
    steps: list[UpgradeStep] = []
    cap = capacity
    for month, amount in zip(months, amounts):
        util = amount / cap * 100
        if util <= critical:
            continue
        needed = amount / (warning / 100)
        new_cap, beyond = next_tier(needed, cap, tiers)
        steps.append(UpgradeStep(month=month, from_capacity=cap, to_capacity=new_cap,
                                 predicted_at_month=amount, utilization_before_pct=util,
                                 beyond_largest_tier=beyond))
        if new_cap <= cap:      # nothing bigger exists - stop, avoid repeating the same step
            break
        cap = new_cap
    return steps


# ------------------------------------------------------------------ analysis
def analyze_capacity(
    forecast: pd.DataFrame,
    current_state: dict[str, float],
    cfg: Optional[dict] = None,
) -> CapacityAnalysis:
    """Compare a resource forecast with current capacity.

    `forecast`: Phase 6 output (month, cpu_peak_percent, ram_peak_gb, storage_gb, network_peak_mbps, ...).
    `current_state`: today's usage - keys cpu_peak_percent, ram_peak_gb, storage_gb, network_peak_mbps.
    """
    cfg = cfg or load_config()
    validate_thresholds(cfg)
    infra, thresholds = cfg["infrastructure"], cfg["thresholds"]
    plan_cfg = cfg["capacity_planning"]

    needed_cols = {"month"} | {spec["column"] for spec in RESOURCES.values()}
    missing = needed_cols - set(forecast.columns)
    if missing:
        raise ValueError(f"forecast is missing columns: {sorted(missing)}")
    missing_now = {spec["column"] for spec in RESOURCES.values()} - set(current_state)
    if missing_now:
        raise ValueError(f"current_state is missing keys: {sorted(missing_now)}")

    fc = forecast.sort_values("month").reset_index(drop=True)
    months = [0] + [int(m) for m in fc["month"]]

    timeline = pd.DataFrame({"month": months})
    analyses: dict[str, ResourceAnalysis] = {}

    for key, spec in RESOURCES.items():
        capacity = float(infra[spec["capacity_key"]])
        warn, crit = float(thresholds[key]["warning"]), float(thresholds[key]["critical"])
        raw = [float(current_state[spec["column"]])] + [float(v) for v in fc[spec["column"]]]

        if key == "cpu":  # forecast is % of current CPU; convert to cores-equivalent
            amounts = [v / 100 * capacity for v in raw]
        else:
            amounts = raw
        utils = [a / capacity * 100 for a in amounts]
        statuses = [classify(u, warn, crit) for u in utils]

        timeline[f"{key}_amount"] = amounts
        timeline[f"{key}_util_pct"] = utils
        timeline[f"{key}_status"] = statuses

        s = pd.Series(statuses)
        m = pd.Series(months)
        peak_i = max(range(len(utils)), key=lambda i: utils[i])
        analyses[key] = ResourceAnalysis(
            resource=key, label=spec["label"], unit=spec["unit"], capacity=capacity,
            warning_pct=warn, critical_pct=crit,
            current_amount=amounts[0], current_util_pct=utils[0],
            peak_amount=amounts[peak_i], peak_util_pct=utils[peak_i], peak_month=months[peak_i],
            first_warning_month=_first_month(m, s, "warning"),
            first_critical_month=_first_month(m, s, "critical"),
            first_exceeded_month=_first_month(m, s, "exceeded"),
            severity=max(statuses, key=SEVERITY_RANK.get),
            current_status=statuses[0],
            upgrade_steps=_plan_upgrades(months, amounts, capacity, warn, crit,
                                         plan_cfg["tiers"][spec["tier_key"]], key),
        )

    timeline["overall_status"] = [
        max((timeline.loc[i, f"{k}_status"] for k in RESOURCES), key=SEVERITY_RANK.get)
        for i in range(len(timeline))
    ]
    return CapacityAnalysis(
        timeline=timeline,
        resources=analyses,
        horizon_months=int(fc["month"].max()),
        lead_time_months=int(plan_cfg["lead_time_months"]),
    )
