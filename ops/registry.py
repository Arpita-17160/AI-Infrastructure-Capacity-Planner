"""Model versioning (Phase 4).

    models/forecaster.joblib, evaluation.csv, training_summary.json   <- the ACTIVE model (unchanged layout:
                                                                          the API and every CLI keep working)
    models/versions/v0001/ ...                                          <- every trained candidate + manifest.json
    models/registry.json                                                <- which version is active / previous

Rules
  * A candidate is first STAGED as a version; the active files are not touched.
  * Promotion copies the staged version over the active files and remembers the old active version
    as `previous`, so there is always a known-good model to roll back to.
  * The active and previous versions are never pruned.
  * An existing active model that predates the registry is snapshotted as a "legacy" version the
    first time it is needed, before anything can overwrite it - existing trained models are kept.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Optional

from ops.locks import file_lock
from ops.store import utcnow

ACTIVE_FILES = ("forecaster.joblib", "evaluation.csv", "training_summary.json")


class ModelRegistry:
    def __init__(self, models_dir: str | Path):
        self.dir = Path(models_dir)
        self.versions_dir = self.dir / "versions"
        self.path = self.dir / "registry.json"

    # --------------------------------------------------------------- state
    def _read(self) -> dict[str, Any]:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {"active": None, "previous": None, "last_id": 0}

    def _write(self, state: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    @property
    def active(self) -> Optional[str]:
        return self._read()["active"]

    @property
    def previous(self) -> Optional[str]:
        return self._read()["previous"]

    def manifest(self, version: str) -> dict[str, Any]:
        return json.loads((self.versions_dir / version / "manifest.json").read_text(encoding="utf-8"))

    def _write_manifest(self, version: str, m: dict[str, Any]) -> None:
        (self.versions_dir / version / "manifest.json").write_text(json.dumps(m, indent=2, default=str), encoding="utf-8")

    def list(self) -> list[dict[str, Any]]:
        st = self._read()
        out = []
        for d in sorted(self.versions_dir.glob("v*")) if self.versions_dir.exists() else []:
            try:
                m = self.manifest(d.name)
            except (OSError, ValueError):
                continue
            m["is_active"], m["is_previous"] = d.name == st["active"], d.name == st["previous"]
            out.append(m)
        return out

    def _next_id(self, state: dict[str, Any]) -> str:
        state["last_id"] += 1
        return f"v{state['last_id']:04d}"

    # ------------------------------------------------------------- legacy
    def adopt_active_if_unregistered(self) -> Optional[str]:
        """Snapshot an existing active model (trained before the registry existed) as a version."""
        state = self._read()
        if state["active"] is not None or not (self.dir / "forecaster.joblib").exists():
            return state["active"]
        version = self._next_id(state)
        target = self.versions_dir / version
        target.mkdir(parents=True)
        for f in ACTIVE_FILES:
            if (self.dir / f).exists():
                shutil.copy2(self.dir / f, target / f)
        self._write_manifest(version, {"version": version, "created_at": utcnow(), "status": "active",
                                       "origin": "legacy (trained before the model registry existed)",
                                       "data_source": "unknown", "data_end": None, "decision": None})
        state["active"] = version
        self._write(state)
        return version

    # -------------------------------------------------------------- stage
    def stage(self, forecaster, manifest: dict[str, Any]) -> str:
        """Save a candidate as a new version. The active model is untouched."""
        state = self._read()
        version = self._next_id(state)
        target = self.versions_dir / version
        forecaster.save(target)
        self._write_manifest(version, {**manifest, "version": version, "created_at": utcnow(), "status": "candidate"})
        self._write(state)
        return version

    # ------------------------------------------------------------ promote
    def promote(self, version: str) -> None:
        with file_lock(self.dir / ".train.lock"):
            self._promote(version)

    def _promote(self, version: str) -> None:
        src = self.versions_dir / version
        if not (src / "forecaster.joblib").exists():
            raise FileNotFoundError(f"version {version} has no forecaster.joblib")
        self.adopt_active_if_unregistered()
        state = self._read()
        old = state["active"]
        self.dir.mkdir(parents=True, exist_ok=True)
        for f in ACTIVE_FILES:                                    # copy next to the target, then atomic replace
            if (src / f).exists():
                tmp = self.dir / (f + ".new")
                shutil.copy2(src / f, tmp)
                os.replace(tmp, self.dir / f)
        state["previous"] = old if old != version else state["previous"]
        state["active"] = version
        self._write(state)
        self._set_status(version, "active")
        if old and old != version:
            self._set_status(old, "previous")

    def rollback(self) -> str:
        with file_lock(self.dir / ".train.lock"):
            return self._rollback()

    def _rollback(self) -> str:
        state = self._read()
        prev = state["previous"]
        if not prev:
            raise LookupError("no previous version to roll back to")
        cur = state["active"]
        src = self.versions_dir / prev
        for f in ACTIVE_FILES:
            if (src / f).exists():
                tmp = self.dir / (f + ".new")
                shutil.copy2(src / f, tmp)
                os.replace(tmp, self.dir / f)
        state["active"], state["previous"] = prev, cur
        self._write(state)
        self._set_status(prev, "active")
        if cur:
            self._set_status(cur, "rolled_back")
        return prev

    def reject(self, version: str, reasons: list[str]) -> None:
        m = self.manifest(version)
        self._write_manifest(version, {**m, "status": "rejected", "decision": {"promoted": False, "reasons": reasons}})

    def _set_status(self, version: str, status: str) -> None:
        try:
            m = self.manifest(version)
        except (OSError, ValueError):
            return
        self._write_manifest(version, {**m, "status": status})

    # -------------------------------------------------------------- prune
    def prune(self, keep: int) -> list[str]:
        """Delete the oldest versions beyond `keep`; the active and previous versions are always kept."""
        st = self._read()
        protected = {st["active"], st["previous"]}
        dirs = sorted(d.name for d in self.versions_dir.glob("v*")) if self.versions_dir.exists() else []
        removable = [v for v in dirs if v not in protected]
        excess = max(len(dirs) - max(keep, len(protected - {None})), 0)
        gone = removable[:excess]
        for v in gone:
            shutil.rmtree(self.versions_dir / v, ignore_errors=True)
        return gone
