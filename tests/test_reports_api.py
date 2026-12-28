"""Tests for the Phase 3 read-only report / drift endpoints."""
import copy
import json
import warnings

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from config import load_config
from ml.dataset_generator import generate_dataset
from ml.forecaster import ResourceForecaster
from ml.preprocessing import build_daily_dataset

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def models():
    hourly = generate_dataset(days=200, seed=11)
    fc = ResourceForecaster(["linear", "hybrid", "prophet"]).fit(build_daily_dataset(hourly))
    return fc, hourly


def make_client(models, models_path):
    fc, hourly = models
    cfg = copy.deepcopy(load_config())
    cfg["forecasting"]["models_dir"] = str(models_path)       # never touch the real models/ folder
    return TestClient(create_app(cfg=cfg, forecaster=fc, historical=hourly, persist=False))


def test_reports_missing_files_are_reported_not_faked(models, tmp_path):
    with make_client(models, tmp_path) as c:
        st = c.get("/reports/status").json()
        assert all(not f["exists"] for f in st["files"].values())
        for path in ("/reports/baselines", "/reports/actual-vs-predicted", "/reports/interval-coverage"):
            d = c.get(path).json()
            assert d["available"] is False and d["rows"] == [] and d["hint"]
        assert c.get("/reports/training-summary").json()["available"] is False


def test_reports_read_existing_files(models, tmp_path):
    pd.DataFrame({"target": ["cpu", "ram"], "model": ["linear", "prophet"], "skill": [0.4, float("nan")]}
                 ).to_csv(tmp_path / "baseline_comparison.csv", index=False)
    pd.DataFrame({"target": ["cpu", "cpu", "ram"], "date": ["2026-01-01"] * 3, "actual": [1, 2, 3],
                  "predicted": [1.1, 2.1, 3.1]}).to_csv(tmp_path / "actual_vs_predicted.csv", index=False)
    (tmp_path / "training_summary.json").write_text(json.dumps({"trained_through": "2026-08-31"}))
    with make_client(models, tmp_path) as c:
        b = c.get("/reports/baselines").json()
        assert b["available"] and len(b["rows"]) == 2 and b["rows"][1]["skill"] is None   # NaN -> null
        assert len(c.get("/reports/actual-vs-predicted").json()["rows"]) == 3
        assert len(c.get("/reports/actual-vs-predicted?target=cpu").json()["rows"]) == 2
        assert c.get("/reports/training-summary").json()["data"]["trained_through"] == "2026-08-31"


def test_reports_unreadable_file_degrades_gracefully(models, tmp_path):
    (tmp_path / "training_summary.json").write_text("{not json")
    (tmp_path / "interval_coverage.csv").write_bytes(b"")
    with make_client(models, tmp_path) as c:
        assert c.get("/reports/training-summary").json()["available"] is False
        assert c.get("/reports/interval-coverage").json()["available"] is False


def test_drift_without_new_days_is_insufficient_data(models, tmp_path):
    with make_client(models, tmp_path) as c:                 # history ends where training ended
        d = c.get("/reports/drift").json()
        assert d["available"] is True
        assert d["report"]["status"] == "insufficient_data"
        assert d["report"]["n_current_days"] < d["data_readiness"]["thresholds"]["min_days"]


def test_drift_unavailable_when_models_not_loaded(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["forecasting"]["models_dir"] = str(tmp_path)
    app = create_app(cfg=cfg, forecaster=None, historical=None, persist=False)
    app.state.service.startup = lambda: None                  # do not train during the test
    with TestClient(app) as c:
        d = c.get("/reports/drift").json()
        assert d["available"] is False and d["report"] is None


def test_report_routes_are_read_only(models, tmp_path):
    with make_client(models, tmp_path) as c:
        assert c.post("/reports/baselines").status_code == 405
        assert c.get("/openapi.json").json()["paths"]["/reports/drift"].keys() == {"get"}


def test_config_endpoint(models, tmp_path):
    with make_client(models, tmp_path) as c:
        d = c.get("/config").json()
        assert d["infrastructure"]["ram_gb"] == 16 and d["thresholds"]["cpu"]["critical"] == 80
        assert d["forecast_months"] == 12 and d["history"]["rows"] > 0
