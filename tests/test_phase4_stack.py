"""Static checks of the Docker setup + smoke-script logic (no Docker daemon needed).
These do NOT prove the containers start; that needs `docker compose up` (see PHASE4_REPORT.md)."""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "docker/docker-compose.yml").read_text())


def test_all_phase1_services_still_present_and_new_ones_added():
    assert {"postgres", "shop", "locust", "collector", "node-exporter", "postgres-exporter", "prometheus"} <= set(COMPOSE["services"])
    assert {"api", "automation", "frontend"} <= set(COMPOSE["services"])


def test_data_volumes_preserved():
    assert {"pgdata", "promdata"} <= set(COMPOSE["volumes"])
    assert any("pgdata" in v for v in COMPOSE["services"]["postgres"]["volumes"])
    assert any("promdata" in v for v in COMPOSE["services"]["prometheus"]["volumes"])


def test_postgres_defaults_unchanged_so_existing_volume_works():
    env = COMPOSE["services"]["postgres"]["environment"]
    assert env["POSTGRES_USER"].endswith(":-shop}") and env["POSTGRES_PASSWORD"].endswith(":-shop}")


def test_api_and_automation_share_state_and_talk_by_service_name():
    for name in ("api", "automation"):
        s = COMPOSE["services"][name]
        assert any(v.endswith(":/app/models") for v in s["volumes"])
        assert any(v.endswith(":/app/data") for v in s["volumes"])
        assert s["environment"]["PROMETHEUS_URL"] == "http://prometheus:9090"
    assert COMPOSE["services"]["automation"]["environment"]["API_URL"] == "http://api:8080"
    assert "DATABASE_URL" not in COMPOSE["services"]["api"]["environment"]      # API never gets DB credentials


def test_dockerfiles_and_proxy_exist_and_agree():
    for f in ("docker/Dockerfile.api", "frontend/Dockerfile", "frontend/nginx.conf", "docker/.env.example"):
        assert (ROOT / f).exists(), f
    assert "proxy_pass http://api:8080/" in (ROOT / "frontend/nginx.conf").read_text()
    assert "VITE_API_BASE_URL=/api" in (ROOT / "frontend/Dockerfile").read_text() or "VITE_API_BASE_URL=$" in (ROOT / "frontend/Dockerfile").read_text()
    for d in ("config", "backend", "ml", "ops", "recommendations", "monitoring"):
        assert f"COPY {d} " in (ROOT / "docker/Dockerfile.api").read_text(), d


def test_no_secrets_in_example_env_other_than_documented_defaults():
    text = (ROOT / "docker/.env.example").read_text()
    assert "POSTGRES_PASSWORD=shop" in text and "# NOTE" in text


def _smoke():
    spec = importlib.util.spec_from_file_location("smoke_stack", ROOT / "scripts/smoke_stack.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_smoke_script_reports_pass_and_fail():
    m = _smoke()

    def ok(url, timeout=5.0):
        return 200, json.dumps({"status": "ok", "active": 0, "runs": [], "active_model": None}).encode()

    assert all(p for _, p, _ in m.run_checks("http://a", "http://u", "http://p", "http://s", fetch=ok))

    def down(url, timeout=5.0):
        if "/api/" in url:
            raise ConnectionRefusedError("api down")
        return ok(url)

    res = m.run_checks("http://a", "http://u", "http://p", "http://s", fetch=down)
    assert any(not p and "proxy" in n for n, p, _ in res)
