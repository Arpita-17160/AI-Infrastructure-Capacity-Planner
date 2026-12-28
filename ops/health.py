"""Health of the services this platform depends on (Phase 4).

Uses only the standard library (urllib) so it works in the slim API image. Nothing here returns
credentials: only reachability, latency and up/down per Prometheus scrape target.

Postgres is checked through Prometheus (the postgres-exporter target's `up`), because the API
itself never opens a database connection and so needs no database password.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

from backend.logging_config import mask_secrets

Fetch = Callable[[str, float], tuple[int, bytes]]


def _http_get(url: str, timeout: float) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:          # noqa: S310 - fixed http(s) URLs from config
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, b""


def check_prometheus(base_url: str, fetch: Fetch = _http_get, timeout: float = 3.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    out: dict[str, Any] = {"name": "prometheus", "url": mask_secrets(base_url), "ok": False,
                           "latency_ms": None, "targets": {}, "detail": None}
    try:
        code, _ = fetch(base_url.rstrip("/") + "/-/ready", timeout)
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if code != 200:
            out["detail"] = f"/-/ready returned HTTP {code}"
            return out
        code, body = fetch(base_url.rstrip("/") + "/api/v1/targets?state=active", timeout)
        if code == 200:
            for t in json.loads(body)["data"]["activeTargets"]:
                job = t.get("labels", {}).get("job", "unknown")
                out["targets"][job] = "up" if t.get("health") == "up" and out["targets"].get(job) != "down" else "down"
        out["ok"] = True
        down = [j for j, h in out["targets"].items() if h == "down"]
        if down:
            out["detail"] = "scrape targets down: " + ", ".join(sorted(down))
    except Exception as exc:                                              # noqa: BLE001 - report, never raise
        out["detail"] = f"{type(exc).__name__}: {mask_secrets(exc)}"
    return out


def check_writable(path: Path, name: str) -> dict[str, Any]:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_test"
        probe.write_text("ok")
        probe.unlink()
        return {"name": name, "ok": True, "detail": None}
    except OSError as exc:
        return {"name": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"}


def dependency_report(cfg: dict, models_loaded: bool, fetch: Fetch = _http_get,
                      data_dir: Optional[Path] = None) -> dict[str, Any]:
    """Overall: ok (all fine) | degraded (optional dependency down) | down (models missing)."""
    from config import resolve_path
    prom = check_prometheus(cfg["prometheus"]["url"], fetch)
    deps = [
        {"name": "models", "ok": models_loaded, "detail": None if models_loaded else "forecasting models not loaded"},
        prom,
        check_writable(data_dir or resolve_path(os.path.dirname(cfg["history"]["path"]) or "data"), "data_dir"),
    ]
    pg = prom["targets"].get("postgres")
    deps.append({"name": "postgres (via exporter)", "ok": pg == "up",
                 "detail": None if pg == "up" else ("no postgres scrape target" if pg is None else "exporter reports down")})
    status = "ok" if all(d["ok"] for d in deps) else ("down" if not models_loaded else "degraded")
    return {"status": status, "dependencies": deps}
