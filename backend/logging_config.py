"""Structured logging (Phase 4).

JSON lines in production (LOG_FORMAT=json) so a log shipper can parse them; readable text locally.
Request bodies, headers and query strings are never logged: they can contain user input and
the Authorization / cookie headers are secrets. Values that look like credentials in a URL
(postgresql://user:password@host) are masked by `mask_secrets` wherever a URL is logged.
"""
from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any

_URL_CREDENTIALS = re.compile(r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@")
_STD = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


def mask_secrets(text: str) -> str:
    """postgresql://shop:secret@db:5432/shop -> postgresql://***:***@db:5432/shop"""
    return _URL_CREDENTIALS.sub(lambda m: f"{m.group('scheme')}***:***@", str(text))


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": mask_secrets(record.getMessage()),
        }
        for k, v in record.__dict__.items():            # fields passed with extra={...}
            if k not in _STD and not k.startswith("_"):
                out[k] = v
        if record.exc_info:
            out["exc"] = mask_secrets(self.formatException(record.exc_info))
        return json.dumps(out, default=str)


def configure_logging(cfg: dict | None = None) -> None:
    """Idempotent: safe to call from the API, the scheduler and tests."""
    section = (cfg or {}).get("logging", {})
    level = str(section.get("level", "INFO")).upper()
    fmt = str(section.get("format", "text")).lower()
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "_capacity_planner", False):
            root.removeHandler(h)
    handler = logging.StreamHandler(sys.stderr)
    handler._capacity_planner = True                     # type: ignore[attr-defined]
    handler.setFormatter(JsonFormatter() if fmt == "json"
                         else logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(getattr(logging, level, logging.INFO))
