"""API-level Phase 4 tests (ops endpoints, rate limit, CORS on 429). Skipped when fastapi/httpx are missing.
NOT executed in the authoring sandbox (no fastapi) - run them with the full requirements installed."""
import copy

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from backend.main import create_app  # noqa: E402
from config import load_config  # noqa: E402
from ops.alerts import AlertManager, Candidate  # noqa: E402
from ops.store import OpsStore  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["ops"]["db_path"] = str(tmp_path / "ops.db")
    cfg["api"]["rate_limit"].update(enabled=True, requests=1000, post_requests=3)
    return TestClient(create_app(cfg, persist=False)), cfg


def test_alert_list_ack_and_404(client):
    c, cfg = client
    am = AlertManager(OpsStore(cfg["ops"]["db_path"]))
    am.raise_alert(Candidate(category="threshold", severity="high", title="CPU", message="m", fingerprint="t:cpu"))
    a = c.get("/alerts").json()["alerts"]
    assert len(a) == 1
    r = c.post(f"/alerts/{a[0]['id']}/acknowledge", json={"by": "me"})
    assert r.status_code == 200 and r.json()["status"] == "acknowledged"
    assert c.post("/alerts/9999/acknowledge", json={}).status_code == 404
    assert c.post("/alerts/1/acknowledge", json={"bogus": 1}).status_code == 422
    assert c.get("/alerts?severity=nope").status_code == 422


def test_write_rate_limit_and_cors_headers_on_429(client):
    c, _ = client
    codes = [c.post("/alerts/1/acknowledge", json={}, headers={"Origin": "http://localhost:5173"}) for _ in range(5)]
    assert codes[-1].status_code == 429
    assert codes[-1].headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert c.get("/health").status_code == 200             # exempt


def test_request_id_header_and_no_secret_in_dependencies(client):
    c, _ = client
    r = c.get("/health/dependencies")
    assert r.headers.get("x-request-id")
    assert "password" not in r.text.lower()
