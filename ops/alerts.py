"""Alerting (Phase 4): rules -> de-duplicated alerts with severity, history and acknowledgement.

Severities, lowest to highest:  low < medium < high < critical.

De-duplication: every alert has a fingerprint (e.g. "threshold:cpu"). While an alert with that
fingerprint is unresolved, a re-detection only bumps `last_seen` / `occurrences` - no new row,
no new notification. When the condition clears the alert is resolved automatically; if it comes
back later it is a NEW alert (so the history shows each episode). Acknowledging says "I have seen
this" without hiding it; if the severity later ESCALATES the alert is reopened.

Rules (thresholds come from config.yaml, nothing is hard-coded here):
  threshold   current CPU/RAM/storage/network vs `thresholds`     warning->medium critical->high exceeded->critical
  capacity    forecast demand vs capacity (from the latest /forecast)
              exceeded within 1 month -> critical, within 3 -> high, later -> medium;
              only crossing a critical threshold -> low
  drift       drift -> high, warning -> medium, insufficient_data -> low ("cannot be assessed")
  dependency  models/Prometheus/Postgres/data dir/API down     models,api -> critical; others -> high
  ingest      repeated ingestion failures -> high; stale real data -> medium
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from ops.store import OpsStore, utcnow

SEVERITIES = ["low", "medium", "high", "critical"]
RANK = {s: i for i, s in enumerate(SEVERITIES)}
STATUS_TO_SEVERITY = {"warning": "medium", "critical": "high", "exceeded": "critical"}


@dataclass
class Candidate:
    fingerprint: str
    category: str
    severity: str
    title: str
    message: str
    resource: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)


class AlertManager:
    def __init__(self, store: OpsStore):
        self.store = store

    # -------------------------------------------------------------- write
    def raise_alert(self, c: Candidate) -> tuple[int, str]:
        """Returns (alert_id, 'created' | 'updated' | 'escalated')."""
        if c.severity not in RANK:
            raise ValueError(f"unknown severity {c.severity!r}")
        now = utcnow()
        with self.store.conn() as db:
            row = db.execute("SELECT * FROM alerts WHERE fingerprint=? AND status!='resolved'",
                             (c.fingerprint,)).fetchone()
            if row is None:
                try:
                    cur = db.execute(
                        "INSERT INTO alerts (fingerprint,category,severity,title,message,resource,status,"
                        "first_seen,last_seen,details) VALUES (?,?,?,?,?,?, 'open', ?,?,?)",
                        (c.fingerprint, c.category, c.severity, c.title, c.message, c.resource, now, now,
                         json.dumps(c.details, default=str)))
                    return int(cur.lastrowid), "created"
                except sqlite3.IntegrityError:                     # raced with another writer: treat as update
                    row = db.execute("SELECT * FROM alerts WHERE fingerprint=? AND status!='resolved'",
                                     (c.fingerprint,)).fetchone()
            escalated = RANK[c.severity] > RANK[row["severity"]]
            reopen = escalated and row["status"] == "acknowledged"
            db.execute(
                "UPDATE alerts SET severity=?, title=?, message=?, details=?, last_seen=?, occurrences=occurrences+1,"
                " status=?, acknowledged_at=?, acknowledged_by=?, ack_note=? WHERE id=?",
                (c.severity, c.title, c.message, json.dumps(c.details, default=str), now,
                 "open" if reopen else row["status"],
                 None if reopen else row["acknowledged_at"], None if reopen else row["acknowledged_by"],
                 None if reopen else row["ack_note"], row["id"]))
            return int(row["id"]), "escalated" if escalated else "updated"

    def sync(self, category: str, candidates: Iterable[Candidate]) -> dict[str, list[int]]:
        """Raise every candidate and auto-resolve this category's alerts that are no longer active."""
        cands = list(candidates)
        out: dict[str, list[int]] = {"created": [], "updated": [], "escalated": [], "resolved": []}
        for c in cands:
            alert_id, outcome = self.raise_alert(c)
            out[outcome].append(alert_id)
        active = {c.fingerprint for c in cands}
        now = utcnow()
        with self.store.conn() as db:
            for r in db.execute("SELECT id, fingerprint FROM alerts WHERE category=? AND status!='resolved'",
                                (category,)).fetchall():
                if r["fingerprint"] not in active:
                    db.execute("UPDATE alerts SET status='resolved', resolved_at=? WHERE id=?", (now, r["id"]))
                    out["resolved"].append(int(r["id"]))
        return out

    def acknowledge(self, alert_id: int, by: str = "operator", note: Optional[str] = None) -> dict[str, Any]:
        with self.store.conn() as db:
            row = db.execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone()
            if row is None:
                raise LookupError(f"alert {alert_id} not found")
            if row["status"] == "open":
                db.execute("UPDATE alerts SET status='acknowledged', acknowledged_at=?, acknowledged_by=?, ack_note=?"
                           " WHERE id=?", (utcnow(), by[:80], (note or "")[:500] or None, alert_id))
            # acknowledged: idempotent; resolved: nothing to acknowledge, returned as is
        return self.get(alert_id)

    # --------------------------------------------------------------- read
    @staticmethod
    def _row(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d["details"] = json.loads(d["details"]) if d.get("details") else {}
        return d

    def get(self, alert_id: int) -> dict[str, Any]:
        with self.store.conn() as db:
            r = db.execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone()
        if r is None:
            raise LookupError(f"alert {alert_id} not found")
        return self._row(r)

    def list(self, status: Optional[str] = None, severity: Optional[str] = None,
             category: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        """status: open | acknowledged | resolved | active (open+acknowledged). Newest first, most severe first."""
        where, args = [], []
        if status == "active":
            where.append("status != 'resolved'")
        elif status:
            where.append("status = ?"); args.append(status)
        if severity:
            where.append("severity = ?"); args.append(severity)
        if category:
            where.append("category = ?"); args.append(category)
        q = "SELECT * FROM alerts" + (" WHERE " + " AND ".join(where) if where else "")
        with self.store.conn() as db:
            rows = db.execute(q + " ORDER BY last_seen DESC, id DESC LIMIT ?", (*args, limit)).fetchall()
        out = [self._row(r) for r in rows]
        out.sort(key=lambda a: -RANK[a["severity"]])
        return out

    def summary(self) -> dict[str, Any]:
        active = self.list("active", limit=1000)
        by_sev = {s: 0 for s in reversed(SEVERITIES)}
        for a in active:
            by_sev[a["severity"]] += 1
        return {"active": len(active), "unacknowledged": sum(a["status"] == "open" for a in active),
                "by_severity": by_sev,
                "highest": next((s for s in reversed(SEVERITIES) if by_sev[s]), None)}


# ============================================================ rules
def threshold_alerts(metrics: dict[str, Any]) -> list[Candidate]:
    """metrics: PlannerService.metrics() output."""
    out = []
    for key, r in metrics["resources"].items():
        if r["status"] == "ok":
            continue
        out.append(Candidate(
            f"threshold:{key}", "threshold", STATUS_TO_SEVERITY[r["status"]],
            f"{r['label']} at {r['utilization_pct']:.0f}% of capacity",
            f"{r['label']} usage {r['usage']} {r['unit']} of {r['capacity']} {r['unit']} "
            f"({r['utilization_pct']:.1f}%) is {r['status']}. Basis: {metrics.get('source', 'historical data')}, "
            f"as of {metrics.get('as_of')}.",
            key, {"utilization_pct": r["utilization_pct"], "status": r["status"]}))
    return out


def capacity_alerts(analysis: Optional[dict[str, Any]], cfg: dict[str, Any]) -> list[Candidate]:
    """From the latest /forecast. NOTE: this is a what-if for that feature, not an observation."""
    if not analysis:
        return []
    rule = cfg["alerts"]["capacity_exhaustion"]
    crit_m, high_m = rule["critical_within_months"], rule["high_within_months"]
    feat = analysis.get("feature", {}).get("feature_name", "the analysed feature")
    out = []
    for b in analysis.get("bottlenecks", []):
        exceeded, critical = b.get("first_exceeded_month"), b.get("first_critical_month")
        if exceeded is not None:
            sev = "critical" if exceeded <= crit_m else "high" if exceeded <= high_m else "medium"
            when = f"demand exceeds capacity in month {exceeded}"
        elif critical is not None:
            sev, when = "low", f"utilisation passes the critical threshold in month {critical}"
        else:
            sev, when = "low", f"utilisation passes the warning threshold in month {b.get('first_warning_month', '?')}"
        out.append(Candidate(
            f"capacity:{b['key']}", "capacity", sev,
            f"{b['resource']} capacity risk: {when}",
            f"Forecast for '{feat}' (generated {analysis.get('generated_at')}): {b['message']}. "
            f"This is a projection for a hypothetical feature rollout, not a measured shortage.",
            b["key"], {"first_exceeded_month": exceeded, "first_critical_month": critical,
                       "peak_utilization_pct": b.get("utilization_pct")}))
    return out


def drift_alerts(report: Optional[dict[str, Any]]) -> list[Candidate]:
    if not report:
        return []
    status = report.get("status")
    if status == "ok":
        return []
    sev = {"drift": "high", "warning": "medium", "insufficient_data": "low"}.get(status)
    if sev is None:
        return []
    if status == "insufficient_data":
        title = "Drift monitoring cannot assess the model yet (not enough new data)"
    else:
        title = f"Model {status} detected"
    return [Candidate("drift:model", "drift", sev, title,
                      "; ".join(report.get("reasons") or []) or "see the drift report",
                      None, {"status": status, "current_period": report.get("current_period"),
                             "n_current_days": report.get("n_current_days")})]


def dependency_alerts(report: dict[str, Any]) -> list[Candidate]:
    out = []
    for d in report["dependencies"]:
        if d["ok"]:
            continue
        key = d["name"].split()[0]
        out.append(Candidate(f"dependency:{key}", "dependency", "critical" if key in ("models", "api") else "high",
                             f"Dependency down: {d['name']}", d.get("detail") or "unreachable", key, {}))
    return out


def ingest_alerts(consecutive_failures: int, threshold: int, stale_hours: Optional[float],
                  stale_limit: float, last_error: Optional[str] = None) -> list[Candidate]:
    out = []
    if consecutive_failures >= threshold:
        out.append(Candidate("ingest:failing", "ingest", "high",
                             f"Metrics ingestion failed {consecutive_failures} times in a row",
                             f"Last error: {last_error or 'unknown'}. No new real observations are being stored.",
                             "ingest", {"consecutive_failures": consecutive_failures}))
    if stale_hours is not None and stale_hours > stale_limit:
        out.append(Candidate("ingest:stale", "ingest", "medium",
                             f"No new real observations for {stale_hours:.0f} h",
                             f"Newest stored real hour is {stale_hours:.1f} h old (limit {stale_limit} h).",
                             "ingest", {"stale_hours": round(stale_hours, 1)}))
    return out
