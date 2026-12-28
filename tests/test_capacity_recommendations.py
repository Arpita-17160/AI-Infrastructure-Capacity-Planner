"""Tests for Phases 7-9: capacity analysis, bottlenecks, recommendations, pipeline."""
import copy
import json
import warnings

import pandas as pd
import pytest

from config import load_config, validate_thresholds
from ml.dataset_generator import generate_dataset
from ml.forecaster import ResourceForecaster
from ml.pipeline import run_full_analysis, to_jsonable
from ml.preprocessing import build_daily_dataset
from ml.workload import FeatureInput
from recommendations.capacity import analyze_capacity, classify, next_tier
from recommendations.engine import (
    RULES,
    Recommendation,
    generate_recommendations,
    storage_growth_pct,
    summarize,
)

warnings.filterwarnings("ignore")

# The illustrative numbers from the project document (RAM: 17 GB in Month 8 vs 16 GB)
DOC_FORECAST = pd.DataFrame(
    {
        "month": range(1, 13),
        "cpu_peak_percent": [35, 40, 45, 52, 57, 62, 70, 75, 80, 84, 88, 91],
        "ram_peak_gb": [9, 10, 11, 12.5, 13.5, 14, 15.5, 17, 18, 19, 20, 21],
        "storage_gb": [210, 235, 260, 290, 320, 350, 380, 410, 430, 450, 465, 480],
        "network_peak_mbps": [320, 360, 410, 470, 530, 600, 660, 720, 770, 820, 860, 890],
    }
)
DOC_NOW = dict(cpu_peak_percent=30, ram_peak_gb=8, storage_gb=200, network_peak_mbps=300)

CALM_FORECAST = pd.DataFrame(
    {
        "month": range(1, 13),
        "cpu_peak_percent": [30 + m for m in range(1, 13)],          # max 42%
        "ram_peak_gb": [6 + 0.1 * m for m in range(1, 13)],          # max 7.2 GB (45%)
        "storage_gb": [200 + m for m in range(1, 13)],               # max 212 GB
        "network_peak_mbps": [300 + 5 * m for m in range(1, 13)],    # max 360 Mbps
    }
)
CALM_NOW = dict(cpu_peak_percent=30, ram_peak_gb=6, storage_gb=200, network_peak_mbps=300)


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def doc_analysis(cfg):
    return analyze_capacity(DOC_FORECAST, DOC_NOW, cfg)


# ------------------------------------------------------------- classify
@pytest.mark.parametrize(
    "util,warn,crit,expected",
    [
        (69.9, 70, 80, "ok"), (70, 70, 80, "warning"), (80, 70, 80, "warning"),
        (80.1, 70, 80, "critical"), (100, 70, 80, "critical"), (100.1, 70, 80, "exceeded"),
        (74.9, 75, 90, "ok"), (75, 75, 90, "warning"), (90, 75, 90, "warning"), (90.1, 75, 90, "critical"),
        (0, 70, 80, "ok"), (500, 70, 80, "exceeded"),
    ],
)
def test_classify_boundaries(util, warn, crit, expected):
    assert classify(util, warn, crit) == expected


def test_threshold_validation():
    cfg = load_config()
    validate_thresholds(cfg)
    bad = copy.deepcopy(cfg)
    bad["thresholds"]["cpu"] = {"warning": 90, "critical": 80}
    with pytest.raises(ValueError, match="cpu"):
        validate_thresholds(bad)
    bad["thresholds"]["cpu"] = {"warning": 70, "critical": 120}
    with pytest.raises(ValueError):
        analyze_capacity(DOC_FORECAST, DOC_NOW, bad)


# ---------------------------------------------------------------- tiers
def test_next_tier_rounds_up_and_handles_limits():
    tiers = [8, 16, 32, 64]
    assert next_tier(20, 16, tiers) == (32.0, False)
    assert next_tier(32, 16, tiers) == (32.0, False)          # exact fit
    assert next_tier(10, 16, tiers) == (32.0, False)          # must be larger than current
    assert next_tier(500, 16, tiers) == (64.0, True)          # beyond the largest tier
    assert next_tier(500, 64, tiers) == (64.0, True)          # already at the largest


# ----------------------------------------------------- document scenario
def test_document_scenario_ram_bottleneck_month_8(doc_analysis):
    ram = doc_analysis.resources["ram"]
    assert ram.first_exceeded_month == 8          # 17 GB > 16 GB, first time
    assert ram.first_critical_month == 7          # 15.5 GB = 96.9% > 90%
    assert ram.first_warning_month == 4           # 12.5 GB = 78% >= 75%
    assert ram.severity == "exceeded"
    top = doc_analysis.bottlenecks()[0]
    assert (top["resource"], top["month"], top["severity"]) == ("RAM", 8, "exceeded")
    assert "17 GB predicted vs 16 GB available" in top["message"]


def test_document_scenario_other_resources_not_exceeded(doc_analysis):
    for key in ("cpu", "storage", "network"):
        assert doc_analysis.resources[key].first_exceeded_month is None
        assert doc_analysis.resources[key].severity == "critical"
    # storage 410 GB < 500 GB and network 720 < 1000 Mbps at Month 8, as in the document
    row8 = doc_analysis.timeline[doc_analysis.timeline.month == 8].iloc[0]
    assert row8["storage_status"] != "exceeded" and row8["network_status"] != "exceeded"


def test_timeline_includes_today_and_all_months(doc_analysis):
    tl = doc_analysis.timeline
    assert list(tl["month"]) == list(range(0, 13))
    assert tl.loc[0, "ram_util_pct"] == pytest.approx(50.0)     # 8 GB / 16 GB
    assert tl.loc[0, "cpu_util_pct"] == pytest.approx(30.0)
    assert tl.loc[0, "overall_status"] == "ok"
    assert tl.loc[12, "overall_status"] == "exceeded"


def test_cpu_amounts_are_cores(doc_analysis):
    tl = doc_analysis.timeline
    assert tl.loc[10, "cpu_amount"] == pytest.approx(0.84 * 8)   # 84% of 8 cores


def test_bottlenecks_sorted_worst_then_earliest(doc_analysis):
    b = doc_analysis.bottlenecks()
    assert b[0]["resource"] == "RAM"                             # only 'exceeded'
    crit = [x for x in b if x["severity"] == "critical"]
    assert [x["month"] for x in crit] == sorted(x["month"] for x in crit)


# --------------------------------------------------------- upgrade steps
def test_ram_upgrade_step_matches_expectation(doc_analysis):
    steps = doc_analysis.resources["ram"].upgrade_steps
    assert len(steps) == 1
    s = steps[0]
    assert (s.month, s.from_capacity, s.to_capacity) == (7, 16, 32)   # 15.5/0.75 = 20.7 -> 32 GB
    assert s.utilization_before_pct == pytest.approx(96.875)
    assert not s.beyond_largest_tier


def test_staged_upgrades_when_growth_is_huge(cfg):
    fc = DOC_FORECAST.copy()
    fc["ram_peak_gb"] = [10, 20, 30, 45, 60, 80, 100, 120, 140, 160, 180, 200]
    steps = analyze_capacity(fc, DOC_NOW, cfg).resources["ram"].upgrade_steps
    caps = [s.to_capacity for s in steps]
    assert caps == sorted(caps) and len(set(caps)) == len(caps)      # strictly increasing
    assert steps[-1].to_capacity >= 200 * 0.75 * 0.9                 # ends comfortably big
    months = [s.month for s in steps]
    assert months == sorted(months)


def test_beyond_largest_tier_terminates_and_is_flagged(cfg):
    fc = DOC_FORECAST.copy()
    fc["ram_peak_gb"] = 5000.0
    steps = analyze_capacity(fc, DOC_NOW, cfg).resources["ram"].upgrade_steps
    assert steps[-1].beyond_largest_tier
    assert len(steps) <= 3                                           # no runaway loop


def test_already_critical_today_gives_month_zero_step(cfg):
    now = dict(DOC_NOW, ram_peak_gb=15.0)                            # 93.8% today
    a = analyze_capacity(DOC_FORECAST, now, cfg)
    assert a.resources["ram"].current_status == "critical"
    assert a.resources["ram"].upgrade_steps[0].month == 0


def test_calm_forecast_has_no_bottlenecks(cfg):
    a = analyze_capacity(CALM_FORECAST, CALM_NOW, cfg)
    assert a.bottlenecks() == []
    assert a.overall_severity == "ok"
    assert all(r.upgrade_steps == [] for r in a.resources.values())
    assert summarize(a)["status"] == "ok"


def test_input_validation(cfg):
    with pytest.raises(ValueError, match="forecast is missing"):
        analyze_capacity(DOC_FORECAST.drop(columns="ram_peak_gb"), DOC_NOW, cfg)
    with pytest.raises(ValueError, match="current_state"):
        analyze_capacity(DOC_FORECAST, {"cpu_peak_percent": 1}, cfg)


# --------------------------------------------------------- recommendations
def _recs(analysis, cfg, factor=None):
    return {r.id: r for r in generate_recommendations(analysis, {"traffic_growth_factor": factor}, cfg)}


def test_ram_recommendation_names_size_and_month(doc_analysis, cfg):
    r = _recs(doc_analysis, cfg)["scale_ram"]
    assert r.priority == "high" and r.resource == "ram"
    assert r.action == "Upgrade RAM from 16 GB to 32 GB before Month 7"
    assert r.deadline_month == 7 and r.start_by_month == 6            # lead time = 1 month
    assert "15.5 GB" in r.reason


def test_every_critical_resource_gets_a_scaling_rec(doc_analysis, cfg):
    recs = _recs(doc_analysis, cfg)
    for key in ("cpu", "ram", "storage", "network"):
        assert f"scale_{key}" in recs


def test_recommendations_sorted_by_priority_then_deadline(doc_analysis, cfg):
    recs = generate_recommendations(doc_analysis, {"traffic_growth_factor": 3.0}, cfg)
    ranks = [{"high": 0, "medium": 1, "low": 2}[r.priority] for r in recs]
    assert ranks == sorted(ranks)
    high = [r.deadline_month for r in recs if r.priority == "high"]
    assert high == sorted(high)


def test_caching_triggered_by_traffic_growth_not_by_ram_alone(cfg):
    ram_only = DOC_FORECAST.copy()
    ram_only["cpu_peak_percent"] = 30.0
    ram_only["network_peak_mbps"] = 300.0
    a = analyze_capacity(ram_only, DOC_NOW, cfg)
    assert a.resources["ram"].severity == "exceeded"
    assert "add_caching" not in _recs(a, cfg, factor=1.2)             # RAM problem alone: no cache advice
    assert "add_caching" in _recs(a, cfg, factor=5.0)                 # big traffic growth: yes


def test_load_balancer_needs_growth_and_cpu_or_network_pressure(doc_analysis, cfg):
    assert "add_load_balancing" in _recs(doc_analysis, cfg, factor=3.0)
    assert "add_load_balancing" not in _recs(doc_analysis, cfg, factor=1.1)


def test_database_growth_rule_uses_configured_trigger(doc_analysis, cfg):
    assert storage_growth_pct(doc_analysis) == pytest.approx((480 - 200) / 200 * 100)
    assert "review_database_growth" in _recs(doc_analysis, cfg)
    calm = analyze_capacity(CALM_FORECAST, CALM_NOW, cfg)
    assert "review_database_growth" not in _recs(calm, cfg)
    strict = copy.deepcopy(cfg)
    strict["recommendations"]["storage_growth_pct_trigger"] = 500
    assert "review_database_growth" not in _recs(doc_analysis, strict)


def test_memory_review_only_when_ram_critical(doc_analysis, cfg):
    assert "review_memory" in _recs(doc_analysis, cfg)
    calm = analyze_capacity(CALM_FORECAST, CALM_NOW, cfg)
    assert "review_memory" not in _recs(calm, cfg)


def test_calm_scenario_gets_only_low_priority_no_action(cfg):
    recs = generate_recommendations(analyze_capacity(CALM_FORECAST, CALM_NOW, cfg), {}, cfg)
    assert [r.id for r in recs] == ["no_action"]
    assert recs[0].priority == "low"


def test_warning_only_resource_gets_medium_watch_not_upgrade(cfg):
    fc = CALM_FORECAST.copy()
    fc["ram_peak_gb"] = [12.0 + 0.05 * m for m in range(1, 13)]      # 75-79%: warning, never critical
    a = analyze_capacity(fc, CALM_NOW, cfg)
    assert a.resources["ram"].severity == "warning"
    recs = _recs(a, cfg)
    assert "scale_ram" not in recs
    assert recs["watch_ram"].priority == "medium" and recs["watch_ram"].deadline_month is None


def test_recommendation_fields_complete_and_serialisable(doc_analysis, cfg):
    for r in generate_recommendations(doc_analysis, {"traffic_growth_factor": 3.0}, cfg):
        assert isinstance(r, Recommendation)
        assert r.id and r.action and r.reason
        assert r.priority in ("high", "medium", "low")
        json.dumps(r.to_dict())


def test_rules_registry_is_extensible(doc_analysis, cfg):
    def custom_rule(a, ctx, c):
        return [Recommendation(id="custom", priority="low", category="planning",
                               action="custom action", reason="custom reason")]
    RULES.append(custom_rule)
    try:
        assert "custom" in _recs(doc_analysis, cfg)
    finally:
        RULES.remove(custom_rule)
    assert "custom" not in _recs(doc_analysis, cfg)


def test_summary_headline(doc_analysis):
    s = summarize(doc_analysis)
    assert s["status"] == "exceeded"
    assert s["headline"].startswith("CAPACITY WARNING: RAM exceeds capacity in Month 8")


# ------------------------------------------------------------- to_jsonable
def test_to_jsonable_handles_nan_numpy_and_frames():
    import numpy as np
    out = to_jsonable({"a": np.float64("nan"), "b": np.int64(3), "c": pd.DataFrame({"x": [1.5, float("inf")]}),
                       "d": pd.Timestamp("2026-01-01"), "e": np.bool_(True)})
    assert out == {"a": None, "b": 3, "c": [{"x": 1.5}, {"x": None}], "d": "2026-01-01T00:00:00", "e": True}
    json.dumps(out, allow_nan=False)


# ----------------------------------------------------------------- pipeline
@pytest.fixture(scope="module")
def small_forecaster():
    hourly = generate_dataset(days=200, seed=11)
    return ResourceForecaster(["linear", "hybrid", "prophet"]).fit(build_daily_dataset(hourly)), hourly


def test_full_pipeline_on_document_example(small_forecaster):
    fc, hourly = small_forecaster
    feature = FeatureInput("Real-time Chat", 10, 1000, 10_000)
    result = run_full_analysis(feature, load_config(), forecaster=fc, historical=hourly)

    d = result.to_dict()
    for key in ("feature", "summary", "current_infrastructure", "workload", "forecast",
                "capacity_timeline", "bottlenecks", "recommendations", "models_used", "assumptions"):
        assert key in d
    json.dumps(d, allow_nan=False)                                    # fully JSON-safe

    assert len(d["forecast"]) == 12 and len(d["capacity_timeline"]) == 13
    assert d["summary"]["status"] in ("critical", "exceeded")         # 10%/month growth is heavy
    assert d["bottlenecks"] and d["recommendations"]
    assert d["recommendations"][0]["priority"] == "high"
    assert d["assumptions"]["traffic_growth_factor"] > 2


def test_pipeline_is_deterministic(small_forecaster):
    fc, hourly = small_forecaster
    feature = FeatureInput("Chat", 5, 500, 10_000)
    a = run_full_analysis(feature, load_config(), forecaster=fc, historical=hourly).to_dict()
    b = run_full_analysis(feature, load_config(), forecaster=fc, historical=hourly).to_dict()
    assert a == b


def test_lighter_feature_weight_gives_fewer_or_later_problems(small_forecaster):
    fc, hourly = small_forecaster
    heavy_cfg, light_cfg = load_config(), load_config()
    light_cfg["workload"]["feature_request_weight"] = 0.1
    feature = FeatureInput("Chat", 5, 1000, 10_000)
    heavy = run_full_analysis(feature, heavy_cfg, forecaster=fc, historical=hourly)
    light = run_full_analysis(feature, light_cfg, forecaster=fc, historical=hourly)
    h = heavy.capacity.resources["cpu"].peak_util_pct
    l = light.capacity.resources["cpu"].peak_util_pct
    assert l < h


def test_pipeline_rejects_invalid_feature(small_forecaster):
    fc, hourly = small_forecaster
    with pytest.raises(ValueError):
        run_full_analysis(FeatureInput("", 5, 500, 10_000), load_config(), forecaster=fc, historical=hourly)
