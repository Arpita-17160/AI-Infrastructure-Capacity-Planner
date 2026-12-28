"""Operational state in one SQLite file (Phase 4): alerts, drift history, pipeline runs.

SQLite (standard library) keeps the platform dependency-free and the file is easy to back up.
It is deliberately separate from the shop's PostgreSQL database and from the Docker volumes that
hold it: nothing here ever touches them.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint TEXT NOT NULL,
    category TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('low','medium','high','critical')),
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    resource TEXT,
    status TEXT NOT NULL CHECK (status IN ('open','acknowledged','resolved')),
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    occurrences INTEGER NOT NULL DEFAULT 1,
    acknowledged_at TEXT,
    acknowledged_by TEXT,
    ack_note TEXT,
    resolved_at TEXT,
    details TEXT
);
-- at most ONE unresolved alert per fingerprint: identical alerts cannot pile up
CREATE UNIQUE INDEX IF NOT EXISTS ux_alert_active ON alerts(fingerprint) WHERE status != 'resolved';
CREATE INDEX IF NOT EXISTS ix_alert_status ON alerts(status, severity);

CREATE TABLE IF NOT EXISTS drift_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    checked_at TEXT NOT NULL,
    status TEXT NOT NULL,
    mode TEXT,
    in_sample INTEGER,
    data_source TEXT,
    n_current_days INTEGER,
    report TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok','skipped','failed')),
    summary TEXT NOT NULL,
    details TEXT
);
CREATE INDEX IF NOT EXISTS ix_runs_job ON pipeline_runs(job, id);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class OpsStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        c = sqlite3.connect(str(self.path), timeout=15)
        c.row_factory = sqlite3.Row
        try:
            c.execute("PRAGMA journal_mode=WAL")
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise
        finally:
            c.close()

    # ------------------------------------------------------------ drift history
    def add_drift_report(self, report: dict[str, Any]) -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO drift_reports (checked_at,status,mode,in_sample,data_source,n_current_days,report)"
                " VALUES (?,?,?,?,?,?,?)",
                (report.get("checked_at") or utcnow(), report["status"], report.get("mode"),
                 int(bool(report.get("in_sample"))), report.get("data_source"),
                 report.get("n_current_days"), json.dumps(report)))
            return int(cur.lastrowid)

    def drift_history(self, limit: int = 50, full: bool = False) -> list[dict[str, Any]]:
        with self.conn() as c:
            rows = c.execute("SELECT * FROM drift_reports ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = {k: r[k] for k in ("id", "checked_at", "status", "mode", "data_source", "n_current_days")}
            d["in_sample"] = bool(r["in_sample"])
            if full:
                d["report"] = json.loads(r["report"])
            out.append(d)
        return out

    # ------------------------------------------------------------ pipeline runs
    def add_run(self, job: str, started_at: str, status: str, summary: str,
                details: Optional[dict] = None) -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO pipeline_runs (job,started_at,finished_at,status,summary,details) VALUES (?,?,?,?,?,?)",
                (job, started_at, utcnow(), status, summary, json.dumps(details, default=str) if details else None))
            return int(cur.lastrowid)

    def runs(self, job: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
        q, args = "SELECT * FROM pipeline_runs", []
        if job:
            q, args = q + " WHERE job=?", [job]
        with self.conn() as c:
            rows = c.execute(q + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
        return [{**{k: r[k] for k in r.keys() if k != "details"},
                 "details": json.loads(r["details"]) if r["details"] else None} for r in rows]

    def consecutive_failures(self, job: str) -> int:
        n = 0
        for r in self.runs(job, limit=50):
            if r["status"] == "failed":
                n += 1
            elif r["status"] == "ok":
                break
        return n
