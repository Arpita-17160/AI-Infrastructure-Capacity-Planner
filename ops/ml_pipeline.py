"""Scheduled evaluation, retraining and gated promotion of the forecasting models (Phase 4).

    python -m ops.scheduler --once ml          # one cycle (the scheduler runs it every automation.ml.interval_hours)

A cycle NEVER trains on insufficient real data. In order:

 1. DATA GATE   real (source="prometheus") data must pass ml.data_readiness: >= history.min_real_days
                COMPLETE days, a usable train/validation split, no dead sensors.   fail -> "skipped"
 2. NEW-DATA    at least automation.ml.retrain_min_new_days complete real days beyond the data the
    GATE        active model was trained on (a model trained on synthetic data counts as "no real
                data seen yet", so the first real-data model is allowed as soon as gate 1 passes).
 3. TRAIN       a candidate on real data only, staged as a new version (the active model is untouched).
 4. PROMOTION   the candidate replaces the active model only if ALL hold:
    CRITERIA      a. on every resource it beats the best naive baseline (skill > min_skill)
                  b. against the active model, scored on the same hold-out days that NEITHER has seen
                     (days after the active model's training data; >= 7 of them are required):
                       - no resource is worse by more than rmse_tolerance_pct (max_targets_worse exceptions), and
                       - the mean RMSE ratio over all resources is <= mean_rmse_ratio_max
                     (per-resource differences on a few days are mostly noise, hence the two-tier rule)
 5. VERSIONING  rejected candidates stay on disk (status "rejected" + reasons) for audit; the previous
                working model is always retained and `ModelRegistry.rollback()` restores it.

Every decision and its reasons are written to the manifest and to `pipeline_runs`.
"""
from __future__ import annotations

import logging
import warnings
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from ml.data_readiness import assess
from ml.evaluation import baseline_comparison, write_reports
from ml.forecaster import TARGET_SPECS, ResourceForecaster, models_dir, train_from_config
from ml.history_store import PROMETHEUS, complete_days, history_path, read_history, select_training_data
from ml.preprocessing import build_daily_dataset, chronological_split
from ops.registry import ModelRegistry
from ops.store import OpsStore, utcnow

log = logging.getLogger("capacity_planner.mlpipeline")
Trainer = Callable[[dict, pd.DataFrame], ResourceForecaster]


def score_on_days(fc: ResourceForecaster, days: pd.DataFrame) -> dict[str, float]:
    """RMSE per resource of `fc` (the model the forecast would pick) on the given daily rows."""
    out = {}
    for target, features in TARGET_SPECS.items():
        _, model = fc._pick(target, days[features], [])
        err = model.predict(days[features], days["date"]) - days[target].to_numpy()
        out[target] = float(np.sqrt(np.mean(err ** 2)))
    return out


MIN_COMPARE_DAYS = 7          # hold-out days that neither model has seen, needed for a fair head-to-head


def _candidate_rmse(cand: ResourceForecaster, target: str, dates) -> float:
    """The candidate's hold-out RMSE for its best model, restricted to `dates`."""
    vp = cand.validation_predictions_
    g = vp[(vp["target"] == target) & (vp["model"] == cand.ranking_[target][0]) & (vp["kind"] == "model")
           & (vp["date"].isin(set(dates)))]
    return float(np.sqrt(np.mean((g["predicted"] - g["actual"]) ** 2))) if len(g) else float("nan")


def evaluate_candidate(cand: ResourceForecaster, incumbent: Optional[ResourceForecaster], holdout: pd.DataFrame,
                       promo: dict[str, Any], incumbent_data_end: Optional[pd.Timestamp] = None) -> dict[str, Any]:
    """Apply the promotion criteria. Returns {promoted, reasons, per_target, ...}.

    Fairness: the head-to-head uses only hold-out days AFTER the data the active model was trained on,
    i.e. days neither model has seen. (Scoring the active model on days it trained on would favour it.)
    """
    min_skill = float(promo["min_skill"])
    tol = float(promo["rmse_tolerance_pct"]) / 100
    allowed_worse = int(promo["max_targets_worse"])
    mean_ratio_max = float(promo.get("mean_rmse_ratio_max", 1.05))

    comp = baseline_comparison(cand)
    best = comp[comp["rank"] == 1].set_index("target")

    unseen = holdout if incumbent_data_end is None else holdout[
        pd.to_datetime(holdout["date"]) > pd.Timestamp(incumbent_data_end).normalize()]
    inc, notes = None, []
    if incumbent is not None:
        if len(unseen) < MIN_COMPARE_DAYS:
            return {"promoted": False, "per_target": {}, "worse_than_active": [], "active_scored": False,
                    "reasons": [f"only {len(unseen)} hold-out day(s) are unseen by the active model "
                                f"(need {MIN_COMPARE_DAYS}) - cannot compare fairly yet"]}
        try:
            inc = score_on_days(incumbent, unseen)
        except Exception as exc:                                    # noqa: BLE001 - e.g. features out of its range
            notes.append(f"active model could not be scored ({type(exc).__name__}); judged on baselines only")

    blocking, per_target, worse = [], {}, []
    for target in TARGET_SPECS:
        row = best.loc[target]
        t = {"model": row["model"], "baseline_rmse": float(row["baseline_rmse"]), "skill": float(row["skill"]),
             "holdout_rmse": float(row["rmse"]), "head_to_head_days": len(unseen),
             "candidate_rmse": None, "active_rmse": None, "beats_baseline": bool(row["skill"] > min_skill)}
        if not t["beats_baseline"]:
            blocking.append(f"{target}: skill {t['skill']:.2f} vs {row['best_baseline']} is not above {min_skill}")
        if inc is not None:
            t["candidate_rmse"] = _candidate_rmse(cand, target, unseen["date"])
            t["active_rmse"] = inc[target]
            if not t["candidate_rmse"] <= inc[target] * (1 + tol):
                worse.append(f"{target}: candidate RMSE {t['candidate_rmse']:.4g} vs active {inc[target]:.4g} "
                             f"(more than {tol:.0%} worse, {len(unseen)} unseen days)")
        per_target[target] = t
    if len(worse) > allowed_worse:
        blocking += worse + [f"{len(worse)} resource(s) worse than the active model (allowed: {allowed_worse})"]
    ratios = [t["candidate_rmse"] / t["active_rmse"] for t in per_target.values()
              if t["active_rmse"] and t["candidate_rmse"] is not None and t["active_rmse"] > 0]
    mean_ratio = float(np.mean(ratios)) if ratios else None
    if mean_ratio is not None and mean_ratio > mean_ratio_max:
        blocking.append(f"on average the candidate's RMSE is {mean_ratio:.2f}x the active model's "
                        f"(limit {mean_ratio_max:.2f}x) on {len(unseen)} unseen days")
    return {"promoted": not blocking, "reasons": blocking or ["all promotion criteria met"] + notes,
            "per_target": per_target, "worse_than_active": worse, "active_scored": inc is not None,
            "mean_rmse_ratio": mean_ratio}


def run_ml_cycle(cfg: dict, store: OpsStore, trainer: Optional[Trainer] = None, history_file=None,
                 registry: Optional[ModelRegistry] = None) -> dict[str, Any]:
    started = utcnow()
    auto = cfg["automation"]["ml"]

    def finish(status: str, summary: str, **details) -> dict[str, Any]:
        store.add_run("ml", started, status, summary, details or None)
        log.info("ml cycle %s: %s", status, summary)
        return {"status": status, "summary": summary, **details}

    try:
        warnings.filterwarnings("ignore")
        registry = registry or ModelRegistry(models_dir(cfg))
        df = read_history(history_file or history_path(cfg))
        real = df[df["source"] == PROMETHEUS]
        min_days = int(cfg["history"]["min_real_days"])
        frac = float(cfg["forecasting"]["validation_fraction"])

        # --- gate 1: enough clean real data
        readiness = assess(df, min_days, frac)
        if not readiness["ready"]:
            return finish("skipped", f"insufficient real data - not training: {readiness['problems'][0]}",
                          problems=readiness["problems"], real_complete_days=readiness.get("complete_days", 0))

        # --- gate 2: enough NEW real data since the active model's training data
        active = registry.adopt_active_if_unregistered()
        data_end = None
        if active:
            end_txt = registry.manifest(active).get("data_end")
            data_end = pd.Timestamp(end_txt) if end_txt else None
        new_days = complete_days(real[real["timestamp"] > data_end]) if data_end is not None else readiness["complete_days"]
        need = int(auto["retrain_min_new_days"])
        if data_end is not None and new_days < need:
            return finish("skipped", f"only {new_days} new complete real day(s) since the active model's data "
                                     f"(need {need}) - not retraining", new_real_days=new_days)

        # --- train on REAL data only
        hourly = select_training_data(df, source=PROMETHEUS, min_real_days=min_days)
        cand = (trainer or train_from_config)(cfg, hourly)
        daily = build_daily_dataset(hourly)
        _, holdout = chronological_split(daily, cand.validation_fraction)

        incumbent = None
        if active:
            try:
                incumbent = ResourceForecaster.load(models_dir(cfg))
            except Exception as exc:                                  # noqa: BLE001
                log.warning("active model unreadable (%s); judging the candidate on baselines only", exc)
        decision = evaluate_candidate(cand, incumbent, holdout, auto["promotion"], data_end)

        version = registry.stage(cand, {
            "origin": "automated retraining", "data_source": hourly.attrs.get("data_source"),
            "data_start": str(hourly["timestamp"].min()), "data_end": str(hourly["timestamp"].max()),
            "real_complete_days": readiness["complete_days"], "holdout_days": len(holdout),
            "trained_through": str(cand.last_date_.date()), "parent": active,
            "best_model_per_target": {t: r[0] for t, r in cand.ranking_.items()},
            "per_target": decision["per_target"], "decision": {"promoted": decision["promoted"], "reasons": decision["reasons"]}})
        if decision["promoted"]:
            registry.promote(version)
            try:
                write_reports(cand, models_dir(cfg))                  # reports on the dashboard follow the active model
            except Exception as exc:                                  # noqa: BLE001
                log.warning("report refresh failed: %s", exc)
            summary = f"promoted {version} (replaces {active or 'nothing'})"
        else:
            registry.reject(version, decision["reasons"])
            summary = f"candidate {version} rejected: " + "; ".join(decision["reasons"])
        pruned = registry.prune(int(auto["keep_versions"]))
        return finish("ok", summary, version=version, promoted=decision["promoted"], reasons=decision["reasons"],
                      per_target=decision["per_target"], pruned=pruned, new_real_days=new_days)
    except Exception as exc:                                          # noqa: BLE001 - never crash the scheduler
        log.exception("ml cycle failed")
        return finish("failed", f"{type(exc).__name__}: {exc}", error=str(exc))
