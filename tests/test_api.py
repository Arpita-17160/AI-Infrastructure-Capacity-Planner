"""Tests for Phase 10: the FastAPI backend."""
import json
import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from config import load_config
from ml.dataset_generator import generate_dataset
from ml.forecaster import ResourceForecaster
from ml.pipeline import run_full_analysis
from ml.preprocessing import build_daily_dataset
from ml.workload import FeatureInput

warnings.filterwarnings("ignore")

DOC_REQUEST = {"feature_name": "Real-time Chat", "user_growth": 10, "requests_per_day": 1000, "current_users": 10000}


@pytest.fixture(scope="module")
def models():
    hourly = generate_dataset(days=200, seed=11)
    fc = ResourceForecaster(["linear", "hybrid", "prophet"]).fit(build_daily_dataset(hourly))
    return fc, hourly


@pytest.fixture
def client(models):
    fc, hourly = models
    app = create_app(forecaster=fc, historical=hourly, persist=False)
    with TestClient(app) as c:
        yield c


def strict_json(response):
    """Parse the body rejecting NaN/Infinity, which are not valid JSON."""
    def refuse(token):
        raise ValueError(f"invalid JSON constant {token}")
    return json.loads(response.text, parse_constant=refuse)


# ------------------------------------------------------------------ health
def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["has_forecast"] is False and body["detail"] is None
    assert body["trained_through"]


def test_root_points_to_docs(client):
    assert client.get("/").json()["docs"] == "/docs"


def test_openapi_lists_every_endpoint(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/health", "/metrics", "/forecast", "/capacity", "/recommendations", "/models"):
        assert p in paths
    assert "post" in paths["/forecast"]


# ---------------------------------------------------------------- forecast
def test_forecast_document_example(client):
    r = client.post("/forecast", json=DOC_REQUEST)
    assert r.status_code == 200
    d = strict_json(r)
    assert len(d["forecast"]) == 12 and len(d["workload"]) == 12 and len(d["capacity_timeline"]) == 13
    assert d["feature"]["feature_name"] == "Real-time Chat"
    assert d["summary"]["status"] in ("critical", "exceeded")
    assert d["bottlenecks"] and d["recommendations"]
    assert d["recommendations"][0]["priority"] == "high"
    assert d["generated_at"].endswith("+00:00")
    # month 1 users match the document: 10,000 at 10% -> 11,000
    assert d["workload"][0]["users"] == 11000 and d["workload"][11]["users"] == 31384


def test_forecast_matches_direct_pipeline_call(client, models):
    fc, hourly = models
    direct = run_full_analysis(
        FeatureInput("Real-time Chat", 10, 1000, 10_000), load_config(), forecaster=fc, historical=hourly
    ).to_dict()
    via_api = client.post("/forecast", json=DOC_REQUEST).json()
    assert via_api["forecast"] == direct["forecast"]
    assert via_api["bottlenecks"] == direct["bottlenecks"]
    assert via_api["recommendations"] == direct["recommendations"]


def test_current_users_defaults_to_history(client, models):
    fc, _ = models
    body = {k: v for k, v in DOC_REQUEST.items() if k != "current_users"}
    d = client.post("/forecast", json=body).json()
    assert d["feature"]["current_users"] == round(fc.current_state_["users"])
    assert d["assumptions"]["current_users_defaulted"] is True
    d2 = client.post("/forecast", json=DOC_REQUEST).json()
    assert d2["assumptions"]["current_users_defaulted"] is False


def test_weight_override_applies_per_request_and_never_leaks(client):
    base_a = client.post("/forecast", json=DOC_REQUEST).json()
    light = client.post("/forecast", json={**DOC_REQUEST, "feature_request_weight": 0.1}).json()
    base_b = client.post("/forecast", json=DOC_REQUEST).json()

    cpu = lambda d: d["forecast"][-1]["cpu_peak_percent"]
    assert cpu(light) < cpu(base_a)
    assert base_a["forecast"] == base_b["forecast"]                  # override did not leak
    assert light["assumptions"]["feature_request_weight"] == 0.1
    assert client.app.state.service.cfg["workload"]["feature_request_weight"] == 1.0


def test_scope_total_is_lighter_than_per_user(client):
    per_user = client.post("/forecast", json=DOC_REQUEST).json()
    total = client.post("/forecast", json={**DOC_REQUEST, "requests_scope": "total"}).json()
    assert total["forecast"][-1]["cpu_peak_percent"] < per_user["forecast"][-1]["cpu_peak_percent"]


def test_zero_requests_is_allowed(client):
    assert client.post("/forecast", json={**DOC_REQUEST, "requests_per_day": 0}).status_code == 200


# -------------------------------------------------------------- validation
@pytest.mark.parametrize(
    "patch",
    [
        {"feature_name": ""},
        {"feature_name": "    "},
        {"feature_name": "x" * 101},
        {"user_growth": 101},
        {"user_growth": -51},
        {"user_growth": "ten"},
        {"requests_per_day": -1},
        {"requests_per_day": 2_000_000},
        {"current_users": 0},
        {"current_users": 10**10},
        {"messages_per_day": -3},
        {"requests_scope": "weekly"},
        {"feature_request_weight": 0},
        {"feature_request_weight": 50},
        {"user_grwoth": 10},                     # typo'd extra field must be rejected, not ignored
    ],
)
def test_invalid_requests_rejected_with_422(client, patch):
    r = client.post("/forecast", json={**DOC_REQUEST, **patch})
    assert r.status_code == 422, patch
    assert r.json()["detail"]


def test_missing_required_fields(client):
    r = client.post("/forecast", json={"feature_name": "Chat"})
    assert r.status_code == 422
    missing = {e["loc"][-1] for e in r.json()["detail"]}
    assert {"user_growth", "requests_per_day"} <= missing


def test_boundary_values_accepted(client):
    for growth in (-50, 100):
        assert client.post("/forecast", json={**DOC_REQUEST, "user_growth": growth}).status_code == 200


def test_nan_and_infinity_rejected(client):
    for token in ("NaN", "Infinity"):
        body = ('{"feature_name":"X","user_growth":' + token + ',"requests_per_day":10}').encode()
        r = client.post("/forecast", content=body, headers={"Content-Type": "application/json"})
        assert r.status_code == 422, token


def test_malformed_json_rejected(client):
    r = client.post("/forecast", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_forecast_rejects_wrong_method(client):
    assert client.get("/forecast").status_code == 405


# --------------------------------------------------- capacity/recommendations
def test_capacity_and_recommendations_404_before_first_forecast(client):
    for path in ("/capacity", "/recommendations"):
        r = client.get(path)
        assert r.status_code == 404
        assert "POST /forecast" in r.json()["detail"]


def test_capacity_after_forecast(client):
    posted = client.post("/forecast", json=DOC_REQUEST).json()
    r = client.get("/capacity")
    assert r.status_code == 200
    d = strict_json(r)
    assert d["generated_at"] == posted["generated_at"]
    assert d["bottlenecks"] == posted["bottlenecks"]
    assert d["capacity_timeline"] == posted["capacity_timeline"]
    assert "recommendations" not in d
    assert client.get("/health").json()["has_forecast"] is True


def test_recommendations_and_priority_filter(client):
    posted = client.post("/forecast", json=DOC_REQUEST).json()
    allr = client.get("/recommendations").json()
    assert allr["recommendations"] == posted["recommendations"]

    high = client.get("/recommendations", params={"priority": "high"}).json()["recommendations"]
    assert high and all(r["priority"] == "high" for r in high)
    assert len(high) < len(allr["recommendations"])
    assert client.get("/recommendations", params={"priority": "urgent"}).status_code == 422


def test_latest_forecast_wins(client):
    client.post("/forecast", json={**DOC_REQUEST, "feature_name": "First"})
    client.post("/forecast", json={**DOC_REQUEST, "feature_name": "Second"})
    assert client.get("/capacity").json()["feature"]["feature_name"] == "Second"


# ----------------------------------------------------------------- metrics
def test_metrics_structure_and_consistency(client):
    d = strict_json(client.get("/metrics", params={"include_live": "false"}))
    assert d["live_host"] is None
    infra = load_config()["infrastructure"]
    assert d["resources"]["ram"]["capacity"] == infra["ram_gb"]
    assert d["resources"]["cpu"]["capacity"] == infra["cpu_cores"]
    for r in d["resources"].values():
        assert r["utilization_pct"] == pytest.approx(r["usage"] / r["capacity"] * 100, abs=0.06)
        assert r["status"] in ("ok", "warning", "critical", "exceeded")
    assert d["users"] > 0 and d["avg_rps"] > 0


def test_metrics_live_host_sample(client):
    live = client.get("/metrics").json()["live_host"]
    assert live is not None
    assert 0 <= live["cpu_usage_percent"] <= 100
    assert live["memory_usage_gb"] > 0


# ------------------------------------------------------------------ models
def test_models_endpoint(client):
    d = strict_json(client.get("/models"))
    assert len(d["evaluation"]) == 5 * 3                              # 5 targets x 3 models
    assert set(d["best_model_per_target"]) == set(d["ranking"])
    for target, ranking in d["ranking"].items():
        assert d["best_model_per_target"][target] == ranking[0]
    assert {"mae", "rmse", "mape"} <= set(d["evaluation"][0])


# -------------------------------------------------------------------- CORS
def test_cors_allows_dashboard_origin_only(client):
    ok = client.options("/forecast", headers={"Origin": "http://localhost:5173",
                                              "Access-Control-Request-Method": "POST"})
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == "http://localhost:5173"

    bad = client.options("/forecast", headers={"Origin": "http://evil.example",
                                               "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


# ----------------------------------------------------------- degraded mode
def test_degraded_when_models_cannot_load(monkeypatch):
    import backend.service as svc

    def boom(*a, **k):
        raise RuntimeError("no training data")

    monkeypatch.setattr(svc, "get_forecaster", boom)
    app = create_app(persist=False)
    with TestClient(app) as c:
        h = c.get("/health").json()
        assert h["status"] == "degraded" and h["model_loaded"] is False
        assert "no training data" in h["detail"]
        for method, path in (("post", "/forecast"), ("get", "/metrics"), ("get", "/models")):
            r = getattr(c, method)(path, **({"json": DOC_REQUEST} if method == "post" else {}))
            assert r.status_code == 503, path
            assert "no training data" in r.json()["detail"]
        assert c.get("/capacity").status_code == 404                    # nothing to serve, but no crash


def test_unexpected_error_returns_generic_500_without_leaking(models, monkeypatch):
    fc, hourly = models
    app = create_app(forecaster=fc, historical=hourly, persist=False)

    def explode(_req):
        raise KeyError("secret internal detail /etc/passwd")

    monkeypatch.setattr(app.state.service, "analyze", explode)
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/forecast", json=DOC_REQUEST)
        assert r.status_code == 500
        assert r.json() == {"detail": "Internal server error"}
        assert "secret" not in r.text


# ------------------------------------------------------------- persistence
def _persist_cfg(tmp_path):
    cfg = load_config()
    cfg["api"]["last_analysis_path"] = str(tmp_path / "last.json")
    return cfg


def test_last_analysis_survives_restart(models, tmp_path):
    fc, hourly = models
    cfg = _persist_cfg(tmp_path)
    with TestClient(create_app(cfg, fc, hourly, persist=True)) as c1:
        posted = c1.post("/forecast", json=DOC_REQUEST).json()
    assert (tmp_path / "last.json").exists()

    with TestClient(create_app(cfg, fc, hourly, persist=True)) as c2:          # "restart"
        assert c2.get("/health").json()["has_forecast"] is True
        assert c2.get("/capacity").json()["generated_at"] == posted["generated_at"]
        assert c2.get("/recommendations").json()["recommendations"] == posted["recommendations"]


@pytest.mark.parametrize("content", ["{corrupt", '{"only": "some keys"}', ""])
def test_corrupt_persisted_file_is_ignored(models, tmp_path, content):
    fc, hourly = models
    cfg = _persist_cfg(tmp_path)
    (tmp_path / "last.json").write_text(content)
    with TestClient(create_app(cfg, fc, hourly, persist=True)) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/capacity").status_code == 404


def test_unwritable_persist_path_does_not_break_forecast(models, tmp_path):
    fc, hourly = models
    cfg = load_config()
    blocker = tmp_path / "afile"
    blocker.write_text("x")
    cfg["api"]["last_analysis_path"] = str(blocker / "sub" / "last.json")     # parent is a file
    with TestClient(create_app(cfg, fc, hourly, persist=True)) as c:
        assert c.post("/forecast", json=DOC_REQUEST).status_code == 200
        assert c.get("/capacity").status_code == 200                          # still served from memory


# ------------------------------------------------------------- concurrency
def test_concurrent_requests_do_not_cross_contaminate(client):
    growths = [2, 4, 6, 8, 10, 12, 14, 16]

    def call(g):
        return g, client.post("/forecast", json={**DOC_REQUEST, "user_growth": g})

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(call, growths))
    for g, r in results:
        assert r.status_code == 200
        d = r.json()
        assert d["feature"]["user_growth_pct"] == g
        assert d["workload"][0]["users"] == int(10_000 * (1 + g / 100))
    # and the stored 'latest' is one of the completed requests, intact
    assert client.get("/capacity").json()["feature"]["user_growth_pct"] in growths


def test_validation_errors_have_clean_shape_and_do_not_echo_input(client):
    secret = "S3CRET-" + "x" * 120                      # too long -> fails max_length
    r = client.post("/forecast", json={**DOC_REQUEST, "feature_name": secret})
    assert r.status_code == 422
    assert secret not in r.text
    for err in r.json()["detail"]:
        assert set(err) == {"loc", "msg", "type"}
