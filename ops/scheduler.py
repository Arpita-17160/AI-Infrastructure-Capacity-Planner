"""The automation loop (Phase 4): ingestion, drift checks, alert evaluation and the ML pipeline.

    python -m ops.scheduler                 # run forever (what the `automation` container does)
    python -m ops.scheduler --once all      # run each job once and exit (cron / smoke test)
    python -m ops.scheduler --once ingest   # ingest | drift | alerts | ml | all

Intervals are in config.yaml -> automation. One slow or failing job never stops the others: each
job is wrapped, its outcome goes to `pipeline_runs`, and the loop carries on. SIGTERM/SIGINT stop
the loop cleanly after the current job.

Single instance: run ONE scheduler per data/ and models/ directory. SQLite and atomic file
replacement make concurrent readers (the API) safe; two schedulers writing would only duplicate work.
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import time
import warnings
from typing import Callable

from backend.logging_config import configure_logging
from config import load_config
from ops.drift_monitor import run_drift_check
from ops.ingest_job import run_ingest
from ops.jobs import run_alert_evaluation
from ops.ml_pipeline import run_ml_cycle
from ops.store import OpsStore

log = logging.getLogger("capacity_planner.scheduler")
JOBS = ("ingest", "drift", "alerts", "ml")


def wait_for_api(api_url: str, timeout: float = 900.0, interval: float = 5.0, fetch=None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> bool:
    """Block until GET {api_url}/ready returns 200 (API up AND models loaded). False on timeout.

    The API is the only process that may create the initial model; automation waits for it."""
    from ops.health import _http_get
    fetch = fetch or _http_get
    deadline, last = clock() + timeout, "no response"
    while True:
        try:
            code, _ = fetch(api_url.rstrip("/") + "/ready", 3.0)
            if code == 200:
                return True
            last = f"HTTP {code}"
        except Exception as exc:                                  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
        if clock() >= deadline:
            log.error("API not ready after %.0fs (%s)", timeout, last)
            return False
        log.info("waiting for API readiness (%s)", last)
        sleep(interval)


def build_jobs(cfg: dict, store: OpsStore) -> dict[str, Callable[[], object]]:
    from backend.service import PlannerService
    service = PlannerService(cfg, persist=True, bootstrap=False)   # never trains: the API owns the initial model
    service.startup()
    api_url = os.environ.get("API_URL")

    def alerts():
        service._maybe_reload(0)                      # follow models promoted by the ml job
        return run_alert_evaluation(cfg, store, service, api_url=api_url)

    return {"ingest": lambda: run_ingest(cfg, store), "drift": lambda: run_drift_check(cfg, store),
            "alerts": alerts, "ml": lambda: run_ml_cycle(cfg, store)}


def intervals(cfg: dict) -> dict[str, float]:
    a = cfg["automation"]
    return {"ingest": a["ingest"]["interval_minutes"] * 60, "drift": a["drift"]["interval_hours"] * 3600,
            "alerts": a["alerts"]["interval_minutes"] * 60, "ml": a["ml"]["interval_hours"] * 3600}


def run_once(jobs: dict[str, Callable], names) -> dict[str, object]:
    out = {}
    for n in names:
        try:
            out[n] = jobs[n]()
        except Exception as exc:                                      # noqa: BLE001
            log.exception("job %s crashed", n)
            out[n] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Capacity-planner automation loop")
    ap.add_argument("--once", choices=[*JOBS, "all"], help="run a job (or all) once and exit")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    cfg = load_config()
    configure_logging(cfg)
    store = OpsStore(cfg["ops"]["db_path"] if os.path.isabs(cfg["ops"]["db_path"])
                     else __import__("config").resolve_path(cfg["ops"]["db_path"]))
    api_url = os.environ.get("API_URL")
    if api_url and os.environ.get("WAIT_FOR_API", "true").lower() != "false":
        if not wait_for_api(api_url, float(os.environ.get("API_WAIT_TIMEOUT", "900"))):
            raise SystemExit(1)                    # container exits non-zero -> restart policy retries
    jobs = build_jobs(cfg, store)

    if args.once:
        res = run_once(jobs, JOBS if args.once == "all" else [args.once])
        for n, r in res.items():
            status = r.get("status") if isinstance(r, dict) else None
            print(f"{n}: {status or 'done'}" + (f" - {r.get('summary')}" if isinstance(r, dict) and r.get("summary") else ""))
        return

    stop = {"now": False}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(now=True))
    every = intervals(cfg)
    # first pass: ingest first so drift/alerts/ml see fresh data; ml waits one full ingest interval
    due = {"ingest": 0.0, "drift": 5.0, "alerts": 10.0, "ml": every["ingest"]}
    start = time.monotonic()
    log.info("scheduler started", extra={"intervals_s": every})
    heartbeat = os.environ.get("HEARTBEAT_FILE", "/tmp/scheduler.heartbeat")
    while not stop["now"]:
        try:
            with open(heartbeat, "w") as fh:                    # liveness for the Docker healthcheck
                fh.write(str(time.time()))
        except OSError:
            pass
        now = time.monotonic() - start
        for name in JOBS:
            if now >= due[name] and not stop["now"]:
                run_once(jobs, [name])
                due[name] = (time.monotonic() - start) + every[name]
        time.sleep(1.0)
    log.info("scheduler stopped")


if __name__ == "__main__":
    main()
