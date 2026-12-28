"""Phase 4 capacity projections: crossing dates, scaling choice + reasoning, cost, organic trend."""
from datetime import date

import pytest

from config import load_config
from recommendations.projection import build_projection, crossing_month, trend_projection

CFG = load_config(use_env=False)


def test_crossing_month_interpolates_and_handles_edges():
    assert crossing_month([50, 70, 90], 80, strict=True) == pytest.approx(1.5)       # halfway between 70 and 90
    assert crossing_month([50, 60], 80, strict=True) is None
    assert crossing_month([85, 90], 80, strict=True) == 0.0                           # already beyond today
    assert crossing_month([70, 80], 80, strict=True) is None                          # "critical" needs > 80
    assert crossing_month([70, 80], 80, strict=False) == pytest.approx(1.0)           # "warning" is >=


def test_trend_projection_dates_and_reliability_flags():
    dates = [f"2026-01-{d:02d}" for d in range(1, 31)]
    util = [40 + 1.0 * i for i in range(30)]                                          # +1 pt/day, ends at 69
    t = trend_projection(dates, util, {"warning": 70, "critical": 80, "exhausted": 100}, date(2026, 1, 30))
    assert t["reliable"] and t["r_squared"] > 0.99
    assert t["crossings"]["critical"]["days_from_now"] == 11 and t["crossings"]["critical"]["date"] == "2026-02-10"
    flat = trend_projection(dates, [50] * 30, {"warning": 70, "critical": 80, "exhausted": 100}, date(2026, 1, 30))
    assert flat["crossings"]["critical"]["date"] is None and "no upward trend" in flat["crossings"]["critical"]["note"]
    assert not flat["reliable"]                                                       # zero variance: no meaningful fit
    short = trend_projection(dates[:5], util[:5], {"warning": 70, "critical": 80, "exhausted": 100}, date(2026, 1, 5))
    assert not short["reliable"] and "5 days" in short["reason"]
    assert not trend_projection(dates[:2], util[:2], {"warning": 70, "critical": 80, "exhausted": 100}, date(2026, 1, 2))["reliable"]


def analysis(cpu_utils, cpu_steps=None, cap=8.0, ram_utils=None):
    n = len(cpu_utils)
    ram_utils = ram_utils or [50.0] * n
    timeline = [{"month": m, "cpu_amount": u / 100 * cap, "cpu_util_pct": u, "ram_amount": r / 100 * 16, "ram_util_pct": r,
                 "storage_amount": 100, "storage_util_pct": 20, "network_amount": 100, "network_util_pct": 10}
                for m, (u, r) in enumerate(zip(cpu_utils, ram_utils))]
    info = lambda label, unit, cap_, util, steps, sev: {   # noqa: E731
        "label": label, "unit": unit, "capacity": cap_, "current_usage": util / 100 * cap_,
        "current_utilization_pct": util, "peak_utilization_pct": util, "peak_month": 0, "severity": sev, "upgrade_steps": steps}
    cur = {"cpu": info("CPU", "cores", cap, cpu_utils[0], cpu_steps or [], "exceeded" if cpu_steps else "ok"),
           "ram": info("RAM", "GB", 16, ram_utils[0], [], "ok"), "storage": info("Storage", "GB", 500, 20, [], "ok"),
           "network": info("Network", "Mbps", 1000, 10, [], "ok")}
    cur["cpu"]["peak_utilization_pct"] = max(cpu_utils)
    return {"generated_at": "2026-12-01T00:00:00+00:00", "feature": {"feature_name": "x"}, "current_infrastructure": cur,
            "capacity_timeline": timeline, "forecast": [{"month": m, "cost_usd": 2000 + 100 * m} for m in range(1, n)]}


def step(frm, to, month=2, beyond=False):
    return {"month": month, "from_capacity": frm, "to_capacity": to, "predicted_at_month": 7.0,
            "utilization_before_pct": 90.0, "beyond_largest_tier": beyond}


def test_scale_up_for_a_modest_increase_with_reasoning_and_cost():
    a = analysis([50, 70, 90, 95], [step(8, 16)])
    p = build_projection(a, CFG, current_monthly_cost_usd=2000)
    cpu = p["resources"]["cpu"]
    assert cpu["scaling"]["strategy"] == "scale_up" and cpu["scaling"]["target_capacity"] == 16
    assert cpu["scaling"]["added_monthly_cost_usd"] == pytest.approx(8 * CFG["cost"]["unit_monthly_usd"]["cpu_core"])
    assert cpu["scaling"]["start_by_month"] == 1                                       # month 2 minus 1-month lead time
    text = " ".join(cpu["scaling"]["reasoning"])
    assert "Scale UP" in text and "lead time" in text and "placeholder" in text
    crit = cpu["with_feature"]["critical"]
    assert crit["date"] == "2027-01-02" or crit["days_from_now"] == round(1.5 * 30.4375)   # 70->90 crosses 80 at month 1.5
    assert p["cost"]["vs_current_pct"] == pytest.approx((2000 + 100 * 3) / 2000 * 100 - 100, abs=0.1)
    assert p["resources"]["ram"]["scaling"]["strategy"] == "none"
    assert "No upgrade needed" in " ".join(p["resources"]["ram"]["scaling"]["reasoning"])


def test_scale_out_when_it_is_a_big_multiple_or_beyond_the_largest_size():
    big = build_projection(analysis([50, 90, 300], [step(8, 32)]), CFG)["resources"]["cpu"]["scaling"]
    assert big["strategy"] == "scale_out" and big["nodes"] >= 2 and "4.0x" in " ".join(big["reasoning"])
    beyond = build_projection(analysis([50, 90, 300], [step(8, 128, beyond=True)]), CFG)["resources"]["cpu"]["scaling"]
    assert beyond["strategy"] == "scale_out" and "largest standard size" in " ".join(beyond["reasoning"])


def test_organic_trend_is_labelled_with_its_data_source_and_added_to_reasoning():
    dates = [f"2026-11-{d:02d}" for d in range(1, 31)]
    hist = {"source": "synthetic (real data has 0 of 30 complete days)", "is_synthetic": True, "dates": dates,
            "util_pct": {k: [30 + 0.5 * i for i in range(30)] for k in ("cpu", "ram", "storage", "network")}}
    p = build_projection(analysis([50, 70, 90], [step(8, 16)]), CFG, hist)
    t = p["resources"]["cpu"]["organic_trend"]
    assert t["is_synthetic"] is True and t["reliable"] and t["data_source"].startswith("synthetic")
    assert "SYNTHETIC" in " ".join(p["resources"]["cpu"]["scaling"]["reasoning"])


def test_every_resource_gets_reasoning_and_cost_basis_is_explicit():
    p = build_projection(analysis([50, 70, 90], [step(8, 16)]), CFG)
    assert all(v["scaling"]["reasoning"] for v in p["resources"].values())
    assert "do not add" in p["cost"]["basis"].lower() and p["cost"]["total_forecast_horizon_usd"] == 2100 + 2200
