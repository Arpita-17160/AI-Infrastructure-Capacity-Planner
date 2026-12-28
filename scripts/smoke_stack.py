"""Smoke test of the running Docker stack (stdlib only).

    python scripts/smoke_stack.py                    # defaults: localhost ports from docker-compose.yml
    python scripts/smoke_stack.py --api http://localhost:8080 --ui http://localhost:3000

Exit code 0 only if every REQUIRED check passes. It reads state only (no POST).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def get(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read()


def run_checks(api: str, ui: str, prom: str, shop: str, fetch=get) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []

    def check(name, fn):
        try:
            out.append((name, True, str(fn())))
        except Exception as exc:                                    # noqa: BLE001
            out.append((name, False, f"{type(exc).__name__}: {exc}"))

    def j(url):
        return json.loads(fetch(url)[1])

    check("api /health", lambda: j(f"{api}/health")["status"])
    check("api /health/dependencies", lambda: j(f"{api}/health/dependencies")["status"])
    check("api /alerts/summary", lambda: j(f"{api}/alerts/summary")["active"])
    check("api /pipeline/runs", lambda: len(j(f"{api}/pipeline/runs")["runs"]))
    check("api /models/versions", lambda: j(f"{api}/models/versions")["active"])
    check("ui index", lambda: fetch(f"{ui}/")[0])
    check("ui -> api proxy (/api/health)", lambda: j(f"{ui}/api/health")["status"])
    check("prometheus ready", lambda: fetch(f"{prom}/-/ready")[0])
    check("shop /docs", lambda: fetch(f"{shop}/docs")[0])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8080")
    ap.add_argument("--ui", default="http://localhost:3000")
    ap.add_argument("--prom", default="http://localhost:9090")
    ap.add_argument("--shop", default="http://localhost:8001")
    a = ap.parse_args()
    results = run_checks(a.api, a.ui, a.prom, a.shop)
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<34} {detail}")
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
