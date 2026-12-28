"""Configuration loader.

Usage:
    from config import load_config
    cfg = load_config()
    cfg["infrastructure"]["ram_gb"]
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _bool(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


# Environment variable -> (config path, converter). Environment wins over config.yaml so the same
# image runs locally and in Docker. Secrets are NOT part of config.yaml and are never read here:
# database passwords live only in the environment of the containers that need them.
ENV_OVERRIDES: dict[str, tuple[tuple[str, ...], Any]] = {
    "PROMETHEUS_URL": (("prometheus", "url"), str),
    "API_HOST": (("api", "host"), str),
    "API_PORT": (("api", "port"), int),
    "CORS_ORIGINS": (("api", "cors_origins"), _csv),
    "RATE_LIMIT_ENABLED": (("api", "rate_limit", "enabled"), _bool),
    "RATE_LIMIT_REQUESTS": (("api", "rate_limit", "requests"), int),
    "RATE_LIMIT_TRUST_PROXY": (("api", "rate_limit", "trust_proxy_headers"), _bool),
    "LOG_LEVEL": (("logging", "level"), str),
    "LOG_FORMAT": (("logging", "format"), str),
    "OPS_DB_PATH": (("ops", "db_path"), str),
    "HISTORY_PATH": (("history", "path"), str),
    "MODELS_DIR": (("forecasting", "models_dir"), str),
}


def apply_env_overrides(cfg: dict[str, Any], env: dict[str, str] | None = None) -> dict[str, Any]:
    env = os.environ if env is None else env
    for name, (keys, conv) in ENV_OVERRIDES.items():
        raw = env.get(name)
        if raw is None or raw == "":
            continue
        node = cfg
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        try:
            node[keys[-1]] = conv(raw)
        except ValueError as exc:
            raise ValueError(f"environment variable {name}={raw!r} is invalid: {exc}") from None
    return cfg


def load_config(path: str | Path | None = None, use_env: bool = True) -> dict[str, Any]:
    """Load the YAML config (config/config.yaml by default), then apply ENV_OVERRIDES."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return apply_env_overrides(cfg) if use_env else cfg


def resolve_path(relative: str | Path) -> Path:
    """Resolve a path from the config relative to the project root."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p


def validate_thresholds(cfg: dict[str, Any]) -> None:
    """Raise ValueError unless every resource has 0 < warning < critical <= 100."""
    for resource, t in cfg["thresholds"].items():
        w, c = t["warning"], t["critical"]
        if not (0 < w < c <= 100):
            raise ValueError(
                f"thresholds.{resource}: need 0 < warning < critical <= 100, got warning={w}, critical={c}"
            )
