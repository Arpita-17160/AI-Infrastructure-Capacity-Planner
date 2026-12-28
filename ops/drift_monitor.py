"""Periodic drift monitoring with stored history (Phase 4).

Runs ml.drift.detect_drift on the active model and the stored history, stores EVERY report
(so drift can be trended and audited) and keeps the alert state in step with the latest result.

Honesty rules, enforced here rather than left to the reader:
  * `insufficient_data` is a status of its own and stays until >= drift.min_days days of new data
    exist after the model's training data. It is never reported as "ok".
  * Drift is only ASSESSED on real data: if the monitored dataset is synthetic the status is forced to
    `insufficient_data` (the raw statistical result is kept as `raw_status` for transparency).
  * `production_validated` is True ONLY when the check was a genuine out-of-sample comparison on
    REAL (prometheus) data with enough days. Synthetic data can never produce it.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from ml.drift import DriftThresholds, detect_drift
from ml.forecaster import ResourceForecaster, models_dir
from ml.history_store import history_path, read_history, select_training_data
from ml.preprocessing import build_daily_dataset
from ops.alerts import AlertManager, drift_alerts
from ops.store import OpsStore, utcnow

log = logging.getLogger("capacity_planner.drift")


def annotate_validation(report: dict[str, Any], min_days: int) -> dict[str, Any]:
    real = str(report.get("data_source", "")).startswith("prometheus")
    if not real and report["status"] != "insufficient_data":
        # "new days" of a generated dataset are not observations of production: do not let them
        # produce a healthy (or alarming) verdict. The raw statistical result stays visible.
        report["raw_status"] = report["status"]
        report["status"] = "insufficient_data"
        report.setdefault("reasons", []).append(
            "the monitored data is synthetic; drift is only assessed on real (prometheus) observations")
    assessed = report["status"] in ("ok", "warning", "drift")
    out_of_sample = not report.get("in_sample", True)
    enough = (report.get("n_current_days") or 0) >= min_days
    report["data_is_real"] = real
    report["production_validated"] = bool(real and assessed and out_of_sample and enough)
    if report["production_validated"]:
        report["validation_note"] = "Out-of-sample check on real production data."
    elif not real:
        report["validation_note"] = ("The monitored data is synthetic, so this is NOT production validation "
                                     "(collect real data: see README, 'Automated ingestion').")
    elif not enough or not assessed:
        report["validation_note"] = (f"Not enough new real observations yet ({report.get('n_current_days') or 0} day(s), "
                                     f"need {min_days}); drift cannot be assessed.")
    else:
        report["validation_note"] = "In-sample window: the model has already seen these days."
    return report


def run_drift_check(cfg: dict, store: OpsStore, forecaster: Optional[ResourceForecaster] = None,
                    history_file=None, last_days: Optional[int] = None) -> dict[str, Any]:
    started = utcnow()
    try:
        fc = forecaster or ResourceForecaster.load(models_dir(cfg))
        df = read_history(history_file or history_path(cfg))
        hourly = select_training_data(df, "auto", int(cfg["history"]["min_real_days"]))
        th = DriftThresholds.from_config(cfg)
        report = detect_drift(fc, build_daily_dataset(hourly), last_days=last_days, thresholds=th).to_dict()
        report.update({"data_source": hourly.attrs["data_source"], "trained_through": str(fc.last_date_.date()),
                       "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        annotate_validation(report, th.min_days)
        store.add_drift_report(report)
        AlertManager(store).sync("drift", drift_alerts(report))
        store.add_run("drift", started, "ok", f"{report['status']}: {report['validation_note']}",
                      {"status": report["status"], "n_current_days": report["n_current_days"]})
        log.info("drift check: %s", report["status"])
        return report
    except Exception as exc:                                          # noqa: BLE001 - never crash the scheduler
        log.exception("drift check failed")
        store.add_run("drift", started, "failed", f"{type(exc).__name__}: {exc}")
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
