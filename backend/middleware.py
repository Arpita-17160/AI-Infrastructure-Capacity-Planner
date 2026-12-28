"""Pure-ASGI middleware (Phase 4): request id + access log, and per-client rate limiting.

Written against the bare ASGI interface (no framework classes) so it can be unit-tested without
an HTTP client and works with any ASGI server.
"""
from __future__ import annotations

import json
import logging
import math
import time
import uuid
from collections import deque
from typing import Callable, Optional

log = logging.getLogger("capacity_planner.http")


class SlidingWindowLimiter:
    """Allow at most `limit` events per `window` seconds per key (exact sliding window)."""

    MAX_KEYS = 10_000

    def __init__(self, limit: int, window: float, clock: Callable[[], float] = time.monotonic):
        if limit < 1 or window <= 0:
            raise ValueError("limit must be >= 1 and window > 0")
        self.limit, self.window, self.clock = limit, window, clock
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str) -> tuple[bool, float]:
        """Returns (allowed, retry_after_seconds). Records the hit only when allowed."""
        now = self.clock()
        q = self._hits.setdefault(key, deque())
        while q and q[0] <= now - self.window:
            q.popleft()
        if len(q) >= self.limit:
            return False, max(q[0] + self.window - now, 0.0)
        q.append(now)
        if len(self._hits) > self.MAX_KEYS:                       # bound memory under a key flood
            self._prune(now)
        return True, 0.0

    def _prune(self, now: float) -> None:
        for k in [k for k, q in self._hits.items() if not q or q[-1] <= now - self.window]:
            del self._hits[k]


def _client_ip(scope: dict, trust_proxy: bool) -> str:
    if trust_proxy:
        for name, value in scope.get("headers", []):
            if name == b"x-forwarded-for":
                return value.decode("latin-1").split(",")[0].strip() or "unknown"
    client = scope.get("client")
    return client[0] if client else "unknown"


async def _json(send, status: int, body: dict, headers: Optional[list] = None) -> None:
    payload = json.dumps(body).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(payload)).encode()), *(headers or [])]})
    await send({"type": "http.response.body", "body": payload})


class RateLimitMiddleware:
    """429 with Retry-After once a client exceeds the configured rate. /health is exempt so
    orchestrators and the dashboard's connection indicator are never throttled."""

    EXEMPT = ("/health", "/ready")

    def __init__(self, app, requests: int = 120, post_requests: int = 20, window_seconds: float = 60,
                 trust_proxy_headers: bool = False, clock: Callable[[], float] = time.monotonic):
        self.app = app
        self.trust_proxy = trust_proxy_headers
        self.any = SlidingWindowLimiter(requests, window_seconds, clock)
        self.writes = SlidingWindowLimiter(post_requests, window_seconds, clock)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") == "OPTIONS" or scope["path"] in self.EXEMPT:
            return await self.app(scope, receive, send)
        ip = _client_ip(scope, self.trust_proxy)
        checks = [self.any.check(ip)]
        if scope.get("method") in ("POST", "PUT", "PATCH", "DELETE"):
            checks.append(self.writes.check(ip))
        denied = [retry for ok, retry in checks if not ok]
        if denied:
            retry = max(1, math.ceil(max(denied)))
            log.warning("rate limit exceeded", extra={"client": ip, "path": scope["path"], "retry_after": retry})
            return await _json(send, 429, {"detail": "Too many requests. Slow down and retry shortly."},
                               [(b"retry-after", str(retry).encode())])
        return await self.app(scope, receive, send)


class RequestLogMiddleware:
    """Adds X-Request-ID and writes one structured log line per request (no bodies / headers / query)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid = uuid.uuid4().hex[:12]
        start, status = time.perf_counter(), {"code": 500}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                message = {**message, "headers": [*message.get("headers", []), (b"x-request-id", rid.encode())]}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            log.info("request", extra={
                "request_id": rid, "method": scope.get("method"), "path": scope.get("path"),
                "status": status["code"], "duration_ms": round((time.perf_counter() - start) * 1000, 1),
                "client": _client_ip(scope, False)})
