"""Cross-process file lock (POSIX flock) so only one process writes the model files at a time."""
from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Iterator

try:
    import fcntl
except ImportError:                                  # non-POSIX: no locking available (documented limitation)
    fcntl = None  # type: ignore[assignment]


@contextlib.contextmanager
def file_lock(path: str | Path, timeout: float = 600.0, poll: float = 0.2) -> Iterator[None]:
    """Block until the lock is held; raise TimeoutError after `timeout` seconds."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a+") as fh:
        if fcntl is not None:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"could not obtain lock {p} within {timeout:.0f}s")
                    time.sleep(poll)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(fh, fcntl.LOCK_UN)
