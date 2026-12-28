"""Startup coordination: only the API may create the initial model; automation waits for readiness."""
import multiprocessing as mp
import time

import pandas as pd
import pytest

from config import load_config
from ops.locks import file_lock
from ops.scheduler import wait_for_api


def test_wait_for_api_returns_when_ready_after_503s():
    codes = iter([503, 503, 200])
    sleeps = []
    ok = wait_for_api("http://api", timeout=100, fetch=lambda u, t: (next(codes), b""), sleep=sleeps.append,
                      clock=lambda: 0.0)
    assert ok and len(sleeps) == 2


def test_wait_for_api_times_out_and_reports_failure():
    t = {"now": 0.0}
    def clock():
        return t["now"]
    def sleep(s):
        t["now"] += s
    def boom(u, to):
        raise ConnectionRefusedError("down")
    assert wait_for_api("http://api", timeout=20, interval=5, fetch=boom, sleep=sleep, clock=clock) is False
    assert t["now"] >= 20


def test_wait_for_api_requests_the_ready_endpoint():
    seen = []
    wait_for_api("http://api:8080/", timeout=1, fetch=lambda u, t: (seen.append(u), (200, b""))[1], sleep=lambda s: None)
    assert seen == ["http://api:8080/ready"]


def test_automation_service_never_trains(tmp_path, monkeypatch):
    from backend.service import PlannerService
    import backend.service as svc
    cfg = load_config()
    cfg["forecasting"]["models_dir"] = str(tmp_path)
    called = []
    monkeypatch.setattr(svc, "get_forecaster", lambda *a, **k: called.append(1))
    s = PlannerService(cfg, persist=False, bootstrap=False)
    s.startup()
    assert not called and not s.ready and "not found" in (s.startup_error or "")
    assert not list(tmp_path.glob("forecaster.joblib*"))              # nothing was written


def _hold(path, hold_s, q):
    with file_lock(path):
        q.put(("in", time.time()))
        time.sleep(hold_s)
        q.put(("out", time.time()))


def test_file_lock_serialises_two_processes(tmp_path):
    lock = tmp_path / ".train.lock"
    q = mp.Queue()
    ps = [mp.Process(target=_hold, args=(lock, 0.6, q)) for _ in range(2)]
    [p.start() for p in ps]
    [p.join(20) for p in ps]
    ev = [q.get(timeout=5) for _ in range(4)]
    kinds = [k for k, _ in sorted(ev, key=lambda e: e[1])]
    assert kinds == ["in", "out", "in", "out"]                         # never two inside at once


def test_file_lock_times_out(tmp_path):
    lock = tmp_path / "l"
    with file_lock(lock):
        q = mp.Queue()
        def attempt():
            pass
        p = mp.Process(target=_try_lock, args=(lock, q))
        p.start(); p.join(10)
        assert q.get(timeout=2) == "timeout"


def _try_lock(path, q):
    try:
        with file_lock(path, timeout=0.5):
            q.put("got")
    except TimeoutError:
        q.put("timeout")


def test_get_forecaster_trains_once_under_concurrency(tmp_path, monkeypatch):
    """Second caller blocked on the lock must load the first caller's model, not train again."""
    import ml.pipeline as pl
    cfg = load_config()
    cfg["forecasting"]["models_dir"] = str(tmp_path)
    trained = []

    class Fake:
        def save(self, d):
            (tmp_path / "forecaster.joblib").write_text("x")
    monkeypatch.setattr(pl, "train_from_config", lambda c, h: (trained.append(1), Fake())[1])
    monkeypatch.setattr(pl.ResourceForecaster, "load", staticmethod(lambda d: "loaded"))
    assert isinstance(pl.get_forecaster(cfg, pd.DataFrame()), Fake)
    assert pl.get_forecaster(cfg, pd.DataFrame()) == "loaded"
    assert len(trained) == 1
