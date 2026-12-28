"""The shop's error counters must exist at 0 from startup so Prometheus rate() sees the first error."""
from fastapi import FastAPI
from prometheus_client import REGISTRY

from sample_app import metrics


def _toy_app() -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {}

    @app.get("/widgets/{wid}")
    async def widget(wid: int):
        return {}

    @app.post("/widgets", status_code=201)
    async def create():
        return {}

    return app


def _value(method, route, status):
    return REGISTRY.get_sample_value("shop_http_requests_total",
                                     {"method": method, "route": route, "status": status})


def test_init_series_registers_zero_valued_series():
    created = metrics.init_series(_toy_app().routes)
    assert created > 0
    assert _value("GET", "/widgets/{wid}", "200") == 0.0
    assert _value("GET", "/widgets/{wid}", "500") == 0.0
    assert _value("POST", "/widgets", "201") == 0.0          # declared success status, not 200
    assert _value("POST", "/widgets", "404") == 0.0
    assert _value("GET", "unmatched", "404") == 0.0


def test_init_series_skips_monitoring_paths_and_head_options():
    metrics.init_series(_toy_app().routes)
    assert _value("GET", "/health", "200") is None
    assert _value("HEAD", "/widgets/{wid}", "200") is None
