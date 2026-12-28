"""Automated Prometheus -> historical dataset ingestion (Phase 4).

One call = one run: find the hours not yet stored, fetch them, merge them (keyed by timestamp, so
re-ingesting an hour replaces it and duplicates are impossible), and record what happened.

    python -m ops.scheduler --once ingest        # from cron, or as the scheduler does every 15 min

Failure handling - every outcome is recorded in `pipeline_runs`, nothing raises:
  skipped   no new COMPLETE hour yet
  failed    Prometheus unreachable / query error / no usable data (missing metrics). The dataset is
            left untouched; consecutive failures raise an alert (see ops.alerts.ingest_alerts)
  ok        rows written; the summary says how many hours were usable of those requested, which
            metrics returned nothing, and the rows the coverage rule dropped

Only rows with source="prometheus" are ever written here. Synthetic rows are never created, changed
or removed by this job (history_store.append_real_rows only replaces rows with the SAME timestamp,
and the synthetic baseline ends on a different date than any live hour).
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import pandas as pd

from backend.logging_config import mask_secrets
from ml.history_store import PROMETHEUS, append_real_rows, history_path, last_real_timestamp
from ml.ingest_prometheus import PrometheusClient, PrometheusError, build_queries, to_hourly
from ops.store import OpsStore, utcnow

log = logging.getLogger("capacity_planner.ingest")


def run_ingest(cfg: dict, store: OpsStore, now: Optional[pd.Timestamp] = None,
               client: Optional[PrometheusClient] = None, path=None) -> dict[str, Any]:
    started = utcnow()
    p = cfg["prometheus"]
    auto = cfg["automation"]["ingest"]
    path = path or history_path(cfg)

    def finish(status: str, summary: str, **details) -> dict[str, Any]:
        store.add_run("ingest", started, status, summary, details or None)
        (log.info if status != "failed" else log.error)("ingest %s: %s", status, summary)
        return {"status": status, "summary": summary, **details}

    try:
        end = (now if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)).floor("h")
        last = last_real_timestamp(path)
        floor_start = end - pd.Timedelta(hours=int(auto["max_hours_per_run"]))
        start = (last + pd.Timedelta(hours=1)) if last is not None else end - pd.Timedelta(hours=24)
        capped = start < floor_start
        if capped:
            start = floor_start
        if start >= end:
            return finish("skipped", "no new complete hour yet", last_real_hour=str(last) if last is not None else None)

        client = client or PrometheusClient(p["url"])
        step = int(p.get("step_seconds", 60))
        queries = build_queries(cfg)
        epoch = lambda ts: ts.tz_localize("UTC").timestamp()          # noqa: E731
        series = {col: client.query_range(q, epoch(start), epoch(end) - step, step) for col, q in queries.items()}
        empty = sorted(c for c, s in series.items() if s.empty)
        hourly = to_hourly(series, p["aggregation"], step, float(p.get("min_hour_coverage", 0.5)))

        wanted = int((end - start) / pd.Timedelta(hours=1))
        if hourly.empty:
            why = (f"these metrics returned no data: {', '.join(empty)}" if empty
                   else "every hour was below the sample-coverage requirement")
            return finish("failed", f"no usable data for {wanted} h requested; {why}",
                          empty_metrics=empty, hours_requested=wanted, hours_usable=0,
                          error="no usable data")
        stats = append_real_rows(hourly, path, source=PROMETHEUS)
        dropped = wanted - len(hourly)
        notes = []
        if capped:
            notes.append(f"catch-up limited to {auto['max_hours_per_run']} h; older gaps need a manual --start")
        if empty:
            notes.append(f"metrics with no data: {', '.join(empty)}")
        if dropped:
            notes.append(f"{dropped} h dropped (insufficient samples)")
        return finish("ok", f"{len(hourly)}/{wanted} h stored (+{stats['rows_added']} new, {stats['rows_replaced']} replaced); "
                            f"{stats['real_complete_days']} complete real days" + (f"; {'; '.join(notes)}" if notes else ""),
                      hours_requested=wanted, hours_usable=len(hourly), hours_dropped=dropped,
                      empty_metrics=empty, notes=notes, **{k: stats[k] for k in
                      ("rows_added", "rows_replaced", "real_rows", "real_complete_days", "total_rows")})
    except (PrometheusError, ValueError, OSError) as exc:             # missing config key, bad CSV, network, ...
        return finish("failed", f"{type(exc).__name__}: {mask_secrets(exc)}", error=mask_secrets(exc))
    except Exception as exc:                                          # noqa: BLE001 - a job must never crash the scheduler
        log.exception("unexpected ingest error")
        return finish("failed", f"unexpected {type(exc).__name__}: {mask_secrets(exc)}", error=mask_secrets(exc))
