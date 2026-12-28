"""Capacity projections (Phase 4): WHEN thresholds are crossed, what scaling to choose, what it costs.

Pure functions over the analysis dict that `POST /forecast` produces plus (optionally) the daily
history; no ML and no I/O, so every number is reproducible from its inputs and every
recommendation carries the reasoning that produced it.

Two different projections are reported and never mixed up:
  * with_feature   the forecast for the analysed feature (a what-if: month m = m months after the
                   forecast was generated)
  * organic_trend  a straight-line extrapolation of the last N days of HISTORICAL peaks, i.e. what
                   happens if nothing changes. Labelled with its data source; reported as unreliable
                   when there are < 14 days or the line fits poorly (R^2 < 0.5), and never when the
                   history is synthetic AND real data exists elsewhere (the caller decides what to pass).

Limits: month -> calendar date uses 30.4375 days per month and linear interpolation between monthly
points; prices are PLACEHOLDERS from config (cost.unit_monthly_usd); scale-up vs scale-out is a
rule of thumb (cost.scale_out.factor_threshold), not an architecture review.
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import Any, Optional

import numpy as np

DAYS_PER_MONTH = 30.4375
LEVELS = ("warning", "critical", "exhausted")
TIER_KEY = {"cpu": "cpu_cores", "ram": "ram_gb", "storage": "storage_gb", "network": "network_mbps"}
PRICE_KEY = {"cpu": "cpu_core", "ram": "ram_gb", "storage": "storage_gb", "network": "network_mbps"}
MIN_TREND_DAYS, MIN_R2 = 14, 0.5


def _level_values(th: dict[str, float]) -> dict[str, float]:
    return {"warning": th["warning"], "critical": th["critical"], "exhausted": 100.0}


def crossing_month(utils: list[float], level: float, strict: bool) -> Optional[float]:
    """Fractional month (0 = now) at which a monthly utilisation series first reaches `level`, interpolating
    linearly between months. `strict`: must exceed the level (critical / exhausted), else reach it (warning)."""
    hit = (lambda u: u > level) if strict else (lambda u: u >= level)
    for m, u in enumerate(utils):
        if hit(u):
            if m == 0:
                return 0.0
            prev = utils[m - 1]
            return (m - 1) + (level - prev) / (u - prev) if u != prev else float(m)
    return None


def _date_from(as_of: date, months: Optional[float]) -> tuple[Optional[str], Optional[int]]:
    if months is None:
        return None, None
    days = int(round(months * DAYS_PER_MONTH))
    return (as_of + timedelta(days=days)).isoformat(), days


def trend_projection(dates: list[str], util_pct: list[float], thresholds: dict[str, float], as_of: date,
                     window_days: int = 60) -> dict[str, Any]:
    """Straight-line projection of historical utilisation (% of configured capacity)."""
    n = min(len(util_pct), window_days)
    y = np.asarray(util_pct[-n:], dtype=float)
    out: dict[str, Any] = {"method": f"linear trend of the last {n} daily peaks", "n_days": n,
                           "window": [dates[-n], dates[-1]] if n else None}
    if n < 3:
        return {**out, "reliable": False, "reason": "fewer than 3 days of history"}
    x = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    pred = intercept + slope * x
    ss_res, ss_tot = float(np.sum((y - pred) ** 2)), float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    now = float(intercept + slope * (n - 1))
    out.update(slope_pct_per_day=round(float(slope), 4), r_squared=round(r2, 3), current_fit_pct=round(now, 1))
    reasons = []
    if n < MIN_TREND_DAYS:
        reasons.append(f"only {n} days (< {MIN_TREND_DAYS})")
    if r2 < MIN_R2:
        reasons.append(f"poor linear fit (R^2 {r2:.2f} < {MIN_R2})")
    out["reliable"], out["reason"] = (not reasons), "; ".join(reasons) or None
    cross = {}
    for name, level in _level_values(thresholds).items():
        if now >= level:
            cross[name] = {"days_from_now": 0, "date": as_of.isoformat(), "note": "already at or above this level"}
        elif slope > 1e-9:
            days = int(math.ceil((level - now) / slope - 1e-9))        # tolerance: float noise must not add a day
            cross[name] = {"days_from_now": days, "date": (as_of + timedelta(days=days)).isoformat(), "note": None}
        else:
            cross[name] = {"days_from_now": None, "date": None, "note": "no upward trend"}
    out["crossings"] = cross
    return out


def _scaling(key: str, info: dict[str, Any], peak_amount: float, cfg: dict, price: float, lead: float,
             trend_note: Optional[str]) -> dict[str, Any]:
    cap, steps = info["capacity"], info["upgrade_steps"]
    unit, label = info["unit"], info["label"]
    tiers = cfg["capacity_planning"]["tiers"][TIER_KEY[key]]
    scale_cfg = cfg["cost"]["scale_out"]
    thr = cfg["thresholds"][key]
    why = [f"{label}: {info['current_utilization_pct']:.0f}% of {cap:g} {unit} today; forecast peak "
           f"{info['peak_utilization_pct']:.0f}% in month {info['peak_month']} "
           f"(warning {thr['warning']}%, critical {thr['critical']}%)."]
    if trend_note:
        why.append(trend_note)
    if not steps:
        why.append(f"No upgrade needed within the horizon: utilisation stays at or below the critical threshold.")
        return {"strategy": "none", "reasoning": why, "target_capacity": cap, "nodes": 1,
                "added_monthly_cost_usd": 0.0, "start_by_month": None}

    final = steps[-1]["to_capacity"]
    first = steps[0]
    beyond = any(s["beyond_largest_tier"] for s in steps)
    factor = final / cap
    start_by = max(first["month"] - math.ceil(lead), 0)
    why.append(f"Utilisation passes the critical level in month {first['month']}; with a {lead:g}-month procurement "
               f"lead time, start by month {start_by}.")
    largest = float(max(tiers))
    target_util = float(scale_cfg["target_utilization_pct"]) / 100
    threshold = float(scale_cfg["factor_threshold"])

    if beyond:
        nodes = max(math.ceil(peak_amount / (target_util * largest)), 2)
        strategy, target = "scale_out", largest
        why.append(f"Scale OUT: even the largest standard size ({largest:g} {unit}) cannot carry the peak of "
                   f"{peak_amount:.1f} {unit} at <= {target_util:.0%} utilisation; use {nodes} x {largest:g} {unit} "
                   f"behind a load balancer (or shard/partition the {label.lower()} workload).")
        added = (nodes * largest - cap) * price
    elif key != "storage" and factor >= threshold:
        nodes = max(math.ceil(peak_amount / (target_util * cap)), 2)
        strategy, target = "scale_out", cap
        why.append(f"Scale OUT: reaching {final:g} {unit} on one machine is {factor:.1f}x today's size (rule of thumb: "
                   f">= {threshold:g}x favours more nodes). {nodes} nodes of today's {cap:g} {unit} keep each at "
                   f"<= {target_util:.0%} at the peak and avoid a single point of failure.")
        added = (nodes - 1) * cap * price
    else:
        nodes, strategy, target = 1, "scale_up", final
        how = {"storage": "Add/expand volume", "network": "Upgrade bandwidth"}.get(key, "Move to a larger instance size")
        why.append(f"Scale UP: {how.lower()} from {cap:g} to {final:g} {unit} ({factor:.1f}x). "
                   f"That keeps the month-{steps[-1]['month']} peak ({steps[-1]['predicted_at_month']:.1f} {unit}) near the "
                   f"warning level ({thr['warning']}%).")
        added = (final - cap) * price
    why.append(f"Estimated extra cost: ~${added:,.0f}/month at placeholder unit price ${price:g} per {unit.rstrip('s')}.")
    return {"strategy": strategy, "reasoning": why, "target_capacity": target, "nodes": nodes,
            "added_monthly_cost_usd": round(added, 2), "start_by_month": start_by,
            "steps": steps}


def build_projection(analysis: dict[str, Any], cfg: dict[str, Any], history: Optional[dict[str, Any]] = None,
                     current_monthly_cost_usd: Optional[float] = None) -> dict[str, Any]:
    """analysis: the /forecast payload.  history: {"source": str, "is_synthetic": bool, "dates": [...],
    "util_pct": {resource_key: [...]}} or None."""
    gen = analysis["generated_at"]
    as_of = datetime.fromisoformat(gen.replace("Z", "+00:00")).date()
    timeline = analysis["capacity_timeline"]
    lead = float(cfg["capacity_planning"]["lead_time_months"])
    prices = cfg["cost"]["unit_monthly_usd"]
    forecast = analysis["forecast"]

    resources: dict[str, Any] = {}
    for key, info in analysis["current_infrastructure"].items():
        th = cfg["thresholds"][key]
        utils = [float(r[f"{key}_util_pct"]) for r in timeline]
        crossings = {}
        for name, level in _level_values(th).items():
            m = crossing_month(utils, level, strict=(name != "warning"))
            d, days = _date_from(as_of, m)
            crossings[name] = {"month": None if m is None else round(m, 2), "date": d, "days_from_now": days,
                               "level_pct": level, "note": None if m is not None else "not reached within the forecast horizon"}
        peak_amount = max(float(r[f"{key}_amount"]) for r in timeline)

        trend = None
        trend_note = None
        if history and key in history["util_pct"]:
            trend = trend_projection(history["dates"], history["util_pct"][key], _level_values(th), as_of)
            trend["data_source"] = history["source"]
            trend["is_synthetic"] = history["is_synthetic"]
            c = trend.get("crossings", {}).get("critical")
            if c and c.get("date") and trend["reliable"]:
                trend_note = (f"Organic trend alone (no new feature, {trend['method']}, R^2 {trend['r_squared']}, "
                              f"{'SYNTHETIC' if history['is_synthetic'] else 'real'} data) reaches the critical level around {c['date']}.")
        resources[key] = {
            "label": info["label"], "unit": info["unit"], "capacity": info["capacity"],
            "current_usage": info["current_usage"], "current_utilization_pct": info["current_utilization_pct"],
            "peak_utilization_pct": info["peak_utilization_pct"], "severity": info["severity"],
            "with_feature": crossings, "organic_trend": trend,
            "scaling": _scaling(key, info, peak_amount, cfg, float(prices[PRICE_KEY[key]]), lead, trend_note),
        }

    # ---- cost
    current_cost = float(current_monthly_cost_usd or 0) or None
    months = []
    for r in forecast:
        row = {"month": r["month"], "monthly_cost_usd": r["cost_usd"]}
        if "cost_usd_lower" in r:
            row["lower"], row["upper"] = r["cost_usd_lower"], r["cost_usd_upper"]
        months.append(row)
    total = float(sum(r["cost_usd"] for r in forecast))
    upgrade = [{"resource": k, "strategy": v["scaling"]["strategy"], "added_monthly_cost_usd": v["scaling"]["added_monthly_cost_usd"],
                "start_by_month": v["scaling"]["start_by_month"]}
               for k, v in resources.items() if v["scaling"]["strategy"] != "none"]
    cost = {
        "monthly": months, "total_forecast_horizon_usd": round(total, 2),
        "current_monthly_usd": current_cost,
        "vs_current_pct": round((forecast[-1]["cost_usd"] / current_cost - 1) * 100, 1) if current_cost else None,
        "recommended_upgrades": upgrade,
        "recommended_upgrades_added_monthly_usd": round(sum(u["added_monthly_cost_usd"] for u in upgrade), 2),
        "basis": ("Monthly run-rate is the ML cost forecast (modelled from storage, network and users). Upgrade costs are a "
                  "SEPARATE estimate from placeholder unit prices in config.yaml (cost.unit_monthly_usd) - do not add "
                  "them to the run-rate, and replace the prices with your provider's before budgeting."),
    }
    first_action = min((v["scaling"]["start_by_month"] for v in resources.values()
                        if v["scaling"]["start_by_month"] is not None), default=None)
    return {
        "generated_at": gen, "as_of": as_of.isoformat(), "feature": analysis.get("feature"),
        "basis": ("with_feature = what-if for the analysed feature; organic_trend = historical trend with no change. "
                  "Dates assume 30.4375 days per month and linear interpolation between monthly forecasts."),
        "resources": resources, "cost": cost,
        "summary": {"first_action_by_month": first_action,
                    "resources_needing_action": [k for k, v in resources.items() if v["scaling"]["strategy"] != "none"]},
    }
