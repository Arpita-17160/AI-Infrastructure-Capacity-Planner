"""Phase 4 reliability: env config, structured logging, rate limiting, dependency health."""
import asyncio
import json
import logging

import pytest

from backend.logging_config import JsonFormatter, configure_logging, mask_secrets
from backend.middleware import RateLimitMiddleware, RequestLogMiddleware, SlidingWindowLimiter
from config import apply_env_overrides, load_config
from ops.health import check_prometheus, dependency_report


# ---------------------------------------------------------------- config
def test_env_overrides_win_and_are_typed():
    cfg = apply_env_overrides(load_config(use_env=False), {
        "PROMETHEUS_URL": "http://prometheus:9090", "API_PORT": "9001",
        "CORS_ORIGINS": "http://a.test, http://b.test", "RATE_LIMIT_ENABLED": "false"})
    assert cfg["prometheus"]["url"] == "http://prometheus:9090"
    assert cfg["api"]["port"] == 9001 and cfg["api"]["cors_origins"] == ["http://a.test", "http://b.test"]
    assert cfg["api"]["rate_limit"]["enabled"] is False


def test_no_env_means_yaml_values_and_bad_value_is_explicit():
    assert apply_env_overrides(load_config(use_env=False), {})["api"]["port"] == 8080
    with pytest.raises(ValueError, match="API_PORT"):
        apply_env_overrides(load_config(use_env=False), {"API_PORT": "abc"})


def test_yaml_holds_no_credentials():
    text = open("config/config.yaml", encoding="utf-8").read().lower()
    assert "password" not in text and "secret" not in text and "token" not in text


# --------------------------------------------------------------- logging
def test_mask_secrets_in_urls_and_json_log_line():
    assert mask_secrets("postgresql://shop:hunter2@db:5432/shop") == "postgresql://***:***@db:5432/shop"
    rec = logging.LogRecord("x", logging.ERROR, "f", 1, "db down: %s", ("postgresql://u:pw@h/db",), None)
    rec.request_id = "abc"
    line = json.loads(JsonFormatter().format(rec))
    assert "pw" not in json.dumps(line) and line["request_id"] == "abc" and line["level"] == "ERROR"


def test_configure_logging_is_idempotent():
    configure_logging({"logging": {"level": "INFO", "format": "json"}})
    configure_logging({"logging": {"level": "INFO", "format": "json"}})
    assert sum(getattr(h, "_capacity_planner", False) for h in logging.getLogger().handlers) == 1


# ---------------------------------------------------------- rate limiting
def test_sliding_window_blocks_then_recovers():
    t = [0.0]
    lim = SlidingWindowLimiter(3, 10, lambda: t[0])
    assert [lim.check("ip")[0] for _ in range(4)] == [True, True, True, False]
    assert lim.check("other")[0] is True                      # keys are independent
    t[0] = 10.5
    assert lim.check("ip")[0] is True


async def _call(app, method="GET", path="/x", client=("1.1.1.1", 1), headers=None):
    sent = []

    async def send(m):
        sent.append(m)

    async def receive():
        return {"type": "http.request", "body": b""}

    await app({"type": "http", "method": method, "path": path, "client": client,
               "headers": headers or []}, receive, send)
    return sent[0]["status"], dict(sent[0]["headers"]), sent


async def _ok_app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"{}"})


def test_middleware_429_with_retry_after_and_health_exempt():
    app = RateLimitMiddleware(_ok_app, requests=2, post_requests=1, window_seconds=60)

    async def run():
        assert (await _call(app))[0] == 200
        assert (await _call(app))[0] == 200
        status, headers, sent = await _call(app)
        assert status == 429 and int(headers[b"retry-after"]) >= 1
        assert "Too many" in json.loads(sent[1]["body"])["detail"]
        assert (await _call(app, path="/health"))[0] == 200           # exempt
        assert (await _call(app, client=("2.2.2.2", 1)))[0] == 200    # other client unaffected
    asyncio.run(run())


def test_post_limit_is_stricter_and_proxy_header_only_when_trusted():
    app = RateLimitMiddleware(_ok_app, requests=100, post_requests=1, window_seconds=60)
    plain = RateLimitMiddleware(_ok_app, requests=1, post_requests=1, window_seconds=60, trust_proxy_headers=True)

    async def run():
        assert (await _call(app, "POST"))[0] == 200
        assert (await _call(app, "POST"))[0] == 429
        assert (await _call(app, "GET"))[0] == 200                    # reads still allowed
        for ip in ("9.9.9.1", "9.9.9.2"):                              # same proxy, different real clients
            assert (await _call(plain, headers=[(b"x-forwarded-for", ip.encode())], client=("10.0.0.1", 1)))[0] == 200
        spoof = RateLimitMiddleware(_ok_app, requests=1, post_requests=1, window_seconds=60)   # not trusted
        assert (await _call(spoof, headers=[(b"x-forwarded-for", b"1.1.1.1")], client=("10.0.0.1", 1)))[0] == 200
        assert (await _call(spoof, headers=[(b"x-forwarded-for", b"2.2.2.2")], client=("10.0.0.1", 1)))[0] == 429
    asyncio.run(run())


def test_request_log_adds_request_id_and_logs_no_query_or_body(caplog):
    app = RequestLogMiddleware(_ok_app)
    with caplog.at_level(logging.INFO, logger="capacity_planner.http"):
        status, headers, _ = asyncio.run(_call(app, path="/forecast"))
    assert status == 200 and len(headers[b"x-request-id"]) == 12
    rec = caplog.records[-1]
    assert rec.path == "/forecast" and rec.status == 200 and rec.duration_ms >= 0
    assert not hasattr(rec, "query") and not hasattr(rec, "body")


# ---------------------------------------------------------------- health
def _targets(**jobs):
    body = {"data": {"activeTargets": [{"labels": {"job": j}, "health": h} for j, h in jobs.items()]}}
    return json.dumps(body).encode()


def test_prometheus_check_reports_targets_and_down_jobs():
    def fetch(url, timeout):
        return (200, b"ready") if url.endswith("/-/ready") else (200, _targets(node="up", postgres="down", shop="up"))
    r = check_prometheus("http://p:9090", fetch)
    assert r["ok"] and r["targets"]["postgres"] == "down" and "postgres" in r["detail"]


def test_prometheus_unreachable_is_reported_not_raised():
    def fetch(url, timeout):
        raise ConnectionRefusedError("postgresql://u:pw@h/db refused")
    r = check_prometheus("http://p:9090", fetch)
    assert r["ok"] is False and "pw" not in r["detail"]


def test_dependency_report_status_levels(tmp_path):
    cfg = load_config(use_env=False)
    good = lambda url, t: (200, b"r") if url.endswith("/-/ready") else (200, _targets(postgres="up"))   # noqa: E731
    def refused(url, t):
        raise OSError("refused")
    assert dependency_report(cfg, True, good, tmp_path)["status"] == "ok"
    assert dependency_report(cfg, True, refused, tmp_path)["status"] == "degraded"
    assert dependency_report(cfg, False, good, tmp_path)["status"] == "down"
    names = [d["name"] for d in dependency_report(cfg, True, good, tmp_path)["dependencies"]]
    assert names == ["models", "prometheus", "data_dir", "postgres (via exporter)"]
