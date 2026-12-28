"""Prometheus application metrics for the shop.

Exposed at GET /metrics (default registry, so prometheus_client's built-in
process_* metrics - the app's own CPU seconds and resident memory - come for
free). Names are prefixed `shop_`.

Run the app with ONE worker: prometheus_client's default registry is per
process. (For several workers set PROMETHEUS_MULTIPROC_DIR; not needed here.)
"""
from __future__ import annotations

import time

from prometheus_client import Counter, Gauge, Histogram

# Buckets suit a small JSON API: 5 ms .. 10 s
_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

HTTP_REQUESTS = Counter(
    "shop_http_requests_total", "HTTP requests handled", ["method", "route", "status"]
)
HTTP_LATENCY = Histogram(
    "shop_http_request_duration_seconds", "HTTP request latency", ["method", "route"],
    buckets=_LATENCY_BUCKETS,
)
HTTP_IN_PROGRESS = Gauge("shop_http_requests_in_progress", "Requests currently being handled")

ORDERS = Counter("shop_orders_total", "Orders placed")
ORDER_VALUE = Counter("shop_order_value_usd_total", "Sum of order value in USD")
CHECKOUT_FAILURES = Counter("shop_checkout_failures_total", "Failed checkouts", ["reason"])

# --- gauges refreshed from the database in the background -----------------
REGISTERED_USERS = Gauge("shop_registered_users", "Rows in users (the planner's `users` driver)")
TOTAL_ORDERS = Gauge("shop_orders_in_db", "Rows in orders")
DATABASE_SIZE_BYTES = Gauge("shop_database_size_bytes", "pg_database_size() of the shop database")
DB_POOL_SIZE = Gauge("shop_db_pool_size", "Connections currently open in the pool")
DB_POOL_AVAILABLE = Gauge("shop_db_pool_available", "Idle connections in the pool")
DB_POOL_WAITING = Gauge("shop_db_pool_requests_waiting", "Requests waiting for a connection")

# Paths that are not real shop traffic (monitoring would inflate requests/sec)
EXCLUDED_PATHS = frozenset({"/metrics", "/health"})


# Statuses worth having a zero-valued series for, so that rate()/increase() see the FIRST error.
# Without this, a series is created by its first increment and Prometheus cannot see the jump
# from "absent" to 1: a one-off error shows as rate 0 (found in Phase 1 verification).
PREREGISTERED_ERROR_STATUSES = ("400", "404", "409", "422", "500")


def init_series(routes) -> int:
    """Create zero-valued request counters/histograms for every real route. Returns series created.

    `routes` are FastAPI/Starlette routes (anything with .path, .methods and optional .status_code).
    /metrics and /health are skipped, as in the middleware. Cardinality stays bounded:
    routes x methods x (success status + the error statuses above), about 70 series for this app.
    """
    created = 0
    for route in routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if not path or not methods or path in EXCLUDED_PATHS:
            continue
        success = str(getattr(route, "status_code", None) or 200)
        for method in sorted(methods - {"HEAD", "OPTIONS"}):
            for status in dict.fromkeys((success, *PREREGISTERED_ERROR_STATUSES)):
                HTTP_REQUESTS.labels(method, path, status)
                created += 1
            HTTP_LATENCY.labels(method, path)
    # requests to unknown URLs are labelled route="unmatched" by the middleware
    HTTP_REQUESTS.labels("GET", "unmatched", "404")
    return created + 1


class MetricsMiddleware:
    """Pure-ASGI middleware: counts requests and times them by route template."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope["path"] in EXCLUDED_PATHS:
            await self.app(scope, receive, send)
            return

        status = 500  # if the app raises before responding
        started = time.perf_counter()

        async def send_wrapper(message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        HTTP_IN_PROGRESS.inc()
        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            HTTP_IN_PROGRESS.dec()
            route = scope.get("route")
            # route template ("/products/{product_id}") keeps label cardinality bounded
            label = getattr(route, "path", None) or "unmatched"
            method = scope["method"]
            HTTP_REQUESTS.labels(method, label, str(status)).inc()
            HTTP_LATENCY.labels(method, label).observe(time.perf_counter() - started)
