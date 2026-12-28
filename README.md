# AI Infrastructure Capacity Planner

Predicts what a new feature (e.g. *Real-time Chat*) will do to your infrastructure over the
next 12 months, detects bottlenecks (e.g. *RAM exceeds capacity in Month 8*), and recommends
actions.

```
Feature input -> Workload forecast -> ML resource forecast -> Capacity analysis
              -> Recommendation engine -> FastAPI -> React dashboard
```

## Roadmap

| # | Phase | Status |
|---|-------|--------|
| 1 | Project structure | Done |
| 2 | Infrastructure monitoring (collector + Prometheus exporter) | Done |
| 3 | Historical dataset (synthetic generator, real-data compatible) | Done |
| 4 | Feature input model (`FeatureInput`) | Done |
| 5 | Workload prediction (users, RPS, concurrent users, messages) | Done |
| 6 | ML forecasting (Prophet, XGBoost, linear, hybrid + MAE/RMSE/MAPE comparison) | Done (LSTM: later, see below) |
| 7 | Capacity analysis (predicted vs. current capacity) | Done |
| 8 | Bottleneck detection (configurable thresholds) | Done |
| 9 | Recommendation engine (rule-based) | Done |
| 10 | FastAPI backend (Done): (`/metrics /forecast /capacity /recommendations /health`) | Done |
| 11 | React dashboard (`frontend/`, Vite + React + Tailwind) | Done; see below |
| 12 | Grafana | |
| 13 | Docker / docker-compose | |
| 14 | Kubernetes | |
| P2 | **ML improvements**: baselines, actual-vs-predicted, prediction intervals, drift detection | Built; see below |
| P1 | **Real workload integration** (shop app + PostgreSQL + Locust + Prometheus -> dataset -> ML) | Built; see below |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands are run from the project root.

## Try it

```bash
# 1. Generate a year of hourly historical metrics (synthetic)  -> data/historical_metrics.csv
python -m ml.dataset_generator

# 2. Predict the workload for a new feature
python -m ml.workload --feature "Real-time Chat" --growth 10 --requests 1000 --users 10000

# 3. See what the collector measures on this machine
python -m monitoring.collector --once

# 4. Start the Prometheus exporter (http://localhost:8000/metrics), logging to data/live_metrics.csv
python -m monitoring.collector --simulate-rps

# 5. Train + compare the forecasting models (saves to models/)
python -m ml.train

# 6. Full pipeline: feature -> workload -> 12-month resource forecast
python -m ml.forecast --feature "Real-time Chat" --growth 10 --requests 1000 --users 10000

# 7. THE FULL ANALYSIS: forecast + bottlenecks + recommendations
python -m ml.analyze --feature "Real-time Chat" --growth 10 --requests 1000 --users 10000
python -m ml.analyze --scope total --weight 0.3     # different assumptions
python -m ml.analyze --json                         # the JSON the API (Phase 10) will return

# 8. Start the REST API (docs at http://127.0.0.1:8080/docs)
python -m backend.main

# 9. Start the dashboard (second terminal; needs Node 18+) -> http://localhost:5173
cd frontend && npm install && cp .env.example .env && npm run dev

# 10. Run the tests

python -m pytest
```

To scrape the exporter with Prometheus: `prometheus --config.file=monitoring/prometheus.yml`.

## Configuration

Everything tunable lives in `config/config.yaml`: current server capacity, bottleneck thresholds,
workload assumptions, dataset settings, and collector settings.

## Assumptions to confirm

These interpretations were made where the project document was ambiguous. Each is one line
in `config/config.yaml` or a `FeatureInput` field, so they are easy to change:

1. **User growth is monthly and compounding.** 10,000 users at 10% gives 11,000 in month 1
   and 31,384 in month 12, matching the document's example.
2. **`requests_per_day` is per active user of the new feature.** Use `--scope total` (or
   `requests_scope="total"`) if you meant the whole feature's daily total.
3. **Adoption ramps up** linearly from 30% to 100% over 6 months.
4. **The dataset is synthetic** until you feed in real metrics. Model accuracy measured on it
   demonstrates that the pipeline works, not real-world accuracy. The generator's relationships
   are linear, which favours linear models; real data may rank the models differently.
5. **A new-feature request costs the same as an existing request** (`feature_request_weight: 1.0`).
   Chat messages are usually lighter, so calibrate this with a load test of the real feature.
6. **Forecasts are demand, not clipped.** CPU of 180% means "needs 1.8x today's CPU".
   Storage growth from the feature's own data (e.g. stored chat messages) is not yet modelled;
   storage currently grows with users only.

## How forecasting works (Phase 6)

```
hourly history -> daily peaks -> 4 candidate models per resource -> chronological hold-out
              -> rank by RMSE -> refit on all data -> forecast from the workload prediction
```

* **Candidates:** `linear` (ridge), `xgboost`, `hybrid` (linear trend + XGBoost on residuals),
  `prophet` (with users/traffic as regressors), and `stacking` (a Ridge meta-model over linear,
  prophet and xgboost). Winners are chosen by validation RMSE per resource, never hard-coded.
  See `models/evaluation.csv` after training.
* **Stacking, done safely for a time series:** the meta-model is trained on OUT-OF-FOLD base
  predictions from a chronological, expanding `TimeSeriesSplit` (never a shuffled k-fold, which
  would let a base model train on data from after the point it predicts). Base models are then
  refit once on all the training data for real predictions. `stacking` is only used for a
  resource if it actually beats the other four on the validation hold-out - on the bundled
  synthetic data it currently wins network and cost, and loses on CPU/RAM/storage (worse than
  Prophet on storage in particular), which is why it is evaluated as a fifth candidate rather
  than assumed to be better.
* **Extrapolation safety:** XGBoost (trees) cannot predict beyond the range it was trained on,
  and a growth forecast is nearly always beyond it. `stacking` inherits this limitation because
  XGBoost is one of its base learners, so it is marked non-extrapolating too. The forecaster
  automatically skips any such model when the forecast leaves the training range, and says so
  in the output notes.
* **Storage** is learned as a daily growth *rate* per user and accumulated from today's level.
* **Backtest** (`tests/test_forecasting.py`): trained on year 1 only, forecast year 2 (users +65%
  beyond training): CPU 0.6%, network 1.0%, storage 0.2%, cost 0.3%, RAM 2.9% MAPE.
  These figures are on synthetic data.
* **Data caveat:** measured RAM/CPU saturate at the hardware limit, so real history from a
  saturated server under-states true demand.
* **LSTM** is deferred: with ~1 year of daily data it is unlikely to beat the models above, and
  it needs a heavy dependency (TensorFlow/PyTorch). It will be added as an optional comparison.

## How capacity analysis works (Phases 7-9)

```
resource forecast -> utilisation % per month -> status -> bottleneck onset months
                  -> staged upgrade plan (real tier sizes) -> rule-based recommendations
```

* **Status per month** (thresholds in `config.yaml`, never in code):
  `ok` < warning <= `warning` <= critical < `critical` <= 100% < `exceeded`. "Exceeded" means
  predicted *demand* is larger than the capacity you have.
* **Bottleneck** = a resource that reaches at least the warning level within the horizon,
  with the first month it hits warning / critical / exceeded. Month 0 is today's state.
* **Upgrade plan:** the first month a resource passes *critical*, size the next standard tier
  so that month lands at or below the *warning* level (comfortable headroom). Repeats if a
  later month needs another step. Tier sizes are in `config.yaml` (`capacity_planning.tiers`);
  replace them with your provider's real options.
* **Lead time:** `start_by_month = deadline - lead_time_months`.
* **Recommendation rules** live in `recommendations/engine.py` (`RULES`); each is a small
  function, so a new rule is one function plus one line. Current rules: scale CPU / RAM /
  storage / network, caching and load balancing (traffic growth), memory review, database
  growth, compression, and a follow-up (load-test and re-run).
* Caching is deliberately **not** recommended for a pure RAM problem, because a cache uses RAM.

**Limits to keep in mind**
* Cost is usage-based only; it does not price the recommended upgrades (no price list is assumed).
* CPU % is taken relative to the machine the history was recorded on (`cpu_cores` in config).
* Thresholds are applied to daily *peaks* (95th percentile CPU/network, maximum RAM), which is
  deliberately conservative.

## REST API (Phase 10)

```bash
python -m backend.main          # http://127.0.0.1:8080 ; interactive docs at /docs
```

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness. `status: "degraded"` means the API is up but the models are not loaded |
| GET | `/metrics` | Current usage vs capacity per resource (`?include_live=false` omits the host sample) |
| POST | `/forecast` | Analyse a feature: workload + 12-month forecast + bottlenecks + recommendations |
| GET | `/capacity` | Capacity timeline and bottlenecks of the **most recent** `/forecast` |
| GET | `/recommendations` | Recommendations of the most recent `/forecast` (`?priority=high\|medium\|low`) |
| GET | `/models` | Model comparison (MAE/RMSE/MAPE) and the best model per resource |
| GET | `/config` | *(Phase 3, read-only)* configured capacity, thresholds, interval level, and which data the models use |
| GET | `/reports/status` | *(Phase 3)* which files in `models/` exist |
| GET | `/reports/training-summary` | *(Phase 3)* `models/training_summary.json` |
| GET | `/reports/baselines` | *(Phase 3)* `models/baseline_comparison.csv` |
| GET | `/reports/actual-vs-predicted` | *(Phase 3)* `models/actual_vs_predicted.csv` (`?target=cpu_peak_percent`) |
| GET | `/reports/interval-coverage` | *(Phase 3)* `models/interval_coverage.csv` |
| GET | `/reports/drift` | *(Phase 3)* drift check computed on request from the stored history; `insufficient_data` when too few new days |

```bash
curl -X POST http://127.0.0.1:8080/forecast -H "Content-Type: application/json" \
  -d '{"feature_name": "Real-time Chat", "user_growth": 10, "requests_per_day": 1000}'
```

**Request fields:** `feature_name` (required), `user_growth` (required, monthly %, -50..100),
`requests_per_day` (required), and optional `current_users` (defaults to the user count in
the history), `messages_per_day`, `feature_type`, `requests_scope` (`per_user` | `total`),
`feature_request_weight` (per-request override of the config value). Unknown fields are
rejected with 422 so typos cannot silently fall back to defaults.

**Status codes:** 200 ok; 404 `/capacity` or `/recommendations` before any forecast has been
run; 422 invalid input; 503 models not loaded; 500 unexpected error (generic message, details
in the server log only).

**Operational notes**
* **No authentication.** Intended for local / internal use. Put it behind a gateway or add
  auth before exposing it beyond your network.
* **Run a single worker.** The latest analysis lives in memory (and in `data/last_analysis.json`
  so it survives a restart); multiple workers would each hold their own copy.
* The API uses port **8080** because the metrics collector uses 8000. CORS allows the origins in
  `config.yaml -> api.cors_origins` (the React dev server ports by default).
* Models are loaded at startup (trained automatically if `models/forecaster.joblib` is missing).
  After replacing the historical data, run `python -m ml.train` and restart the API.
* `live_host` in `/metrics` describes the machine running the API, not necessarily the
  infrastructure you are planning; the other fields come from the historical data.

## Real workload integration (Phase 1 of the next stage)

Replaces "synthetic only" with a real loop:

```
Locust users --> FastAPI shop --> PostgreSQL
                    |  /metrics (requests, latency, users, DB size, process CPU/RSS)
collector (psutil) -+--> Prometheus --PromQL--> ml.ingest_prometheus --> data/historical_metrics.csv
 (or node_exporter)       :9090                  (hourly rows)            (source = prometheus)
                                                                              |
                                                          ml.train / API --> load_historical() --> forecaster
```

| Piece | Where |
|-------|-------|
| Shop (products, users, cart, atomic checkout, search) | `sample_app/` (+ `sample_app/sql/`) |
| Load test (3 visitor types, optional daily traffic cycle) | `loadtest/locustfile.py` |
| Prometheus scrape config (local / docker) | `monitoring/prometheus.yml`, `docker/prometheus.docker.yml` |
| Whole stack in containers | `docker/docker-compose.yml` |
| Prometheus -> dataset | `ml/ingest_prometheus.py`, `ml/history_store.py` |
| Tests | `tests/test_prometheus_ingest.py` |

### Run it (local, no Docker)

```bash
pip install -r requirements.txt
# 1. PostgreSQL (any 14+):  createuser shop -P ; createdb -O shop shop      (password: shop)
export DATABASE_URL=postgresql://shop:shop@localhost:5432/shop
uvicorn sample_app.main:app --port 8001          # creates tables + 2000 products on first start; keep ONE worker
python -m monitoring.collector                   # host CPU/RAM/disk/network -> :8000
prometheus --config.file=monitoring/prometheus.yml
# 2. Drive traffic (UI at :8089, or headless):
locust -f loadtest/locustfile.py --host http://localhost:8001 --headless -u 50 -r 5 -t 1h
#    for realistic day/night traffic over days:
LOCUST_SHAPE=daily locust -f loadtest/locustfile.py --host http://localhost:8001 --headless
# 3. Pull what Prometheus saw into the dataset (safe to re-run / run hourly from cron):
python -m ml.ingest_prometheus --dry-run          # look first
python -m ml.ingest_prometheus                    # everything since the last ingest
python -m ml.ingest_prometheus --retrain          # ... and retrain the models
```
Or: `cd docker && docker compose up --build -d` (Shop :8001, Locust :8089, Prometheus :9090).

### What is collected

| Dataset column | Prometheus source |
|---|---|
| `cpu_usage_percent`, `memory_usage_gb/percent`, `storage_used_gb`, `network_mbps` | collector gauges (default), or node_exporter with `prometheus.query_preset: node_exporter` |
| `requests_per_second` | `rate(shop_http_requests_total[1m])` (`/metrics` and `/health` excluded) |
| `users` | `shop_registered_users` (rows in the `users` table) |
| `database_size_gb` | `pg_database_size()` via `shop_database_size_bytes` |
| `cloud_cost_usd` | **not measured** - modelled from storage, network and users with the synthetic generator's cost coefficients |

The collector also exports `disk_usage_percent`, `disk_read_mb`, `disk_write_mb`, and the shop exports
latency histograms, in-flight requests, orders and DB-pool gauges; these are visible in Prometheus but
the forecasting models do not use them yet (the dataset schema is unchanged). All PromQL is in
`config/config.yaml -> prometheus.queries`.

### How the real data meets the ML pipeline

* `data/historical_metrics.csv` gains a `source` column (`synthetic` / `prometheus`). Your original
  file is copied to `historical_metrics.pre_phase1.csv` the first time it is modified. Files without
  the column still load (read as synthetic).
* Only **complete hours** are stored; an hour needs >= 50% of its samples. Re-ingesting the same window
  replaces those rows (no duplicates).
* **Real and synthetic rows are not mixed for training.** They describe different systems and their
  timestamps are months apart, so a model fed both would learn the jump. `load_historical()` defaults to
  `source="auto"`: synthetic until `history.min_real_days` (30) complete days of real data exist, then
  real only. The choice is shown by `python -m ml.train` ("Training data: ...") and in the analysis
  `assumptions.data_source`. Override with `python -m ml.train --source all|synthetic|prometheus`.
* After new data arrives, retrain (`--retrain` or `python -m ml.train`) and restart the API.
* Fix made on the way: the daily storage growth rate is now divided by the number of days between rows,
  so a collector outage does not look like a burst of growth.

### Limits to keep in mind

* A load-tested toy shop on one machine is a **different system** from the infrastructure you are planning for.
  Its measured scale (users, RPS, resources) is what the models will extrapolate from - use it to
  calibrate `feature_request_weight` and to validate the pipeline, not as a production forecast.
* Locust users are simulated; their behaviour, not your customers', drives the numbers. 30 days of
  data means 30 days of load - run `LOCUST_SHAPE=daily` for a realistic daily pattern.
* Run the shop with one worker (Prometheus client registry is per process).

## Phase 1 verification and data readiness

```bash
python -m monitoring.verify_phase1 --window 10m        # targets, CPU/RAM/disk/network, request rate, latency, errors
python -m monitoring.verify_phase1 --locust-csv run/locust_stats_history.csv --json report.json
python -m ml.data_readiness                            # is the real history enough to validate the models?
```

`verify_phase1` exits 1 on any FAIL. It checks (1) every scrape job is UP and fresh, (2) host metrics are
present, in range, moving, and equal to an independent psutil reading, (3) request rate, latency
quantiles (from the histogram), 4xx and 5xx error rates, and request counts against Locust's own
count, (4) every PromQL in `config.yaml` returns exactly one series (what `ml.ingest_prometheus` needs).

Findings from the first run, and what was done:

* **Fixed:** the shop's error counters were created by the first error, so Prometheus `rate()` /
  `increase()` reported 0 for errors that happened once or twice (9 client errors read as 0.00%).
  `sample_app/metrics.py::init_series` now pre-registers the series at 0 (`tests/test_app_metrics_init.py`).
* **Not a bug, but know it:** CPU % and RAM % are relative to the machine the collector runs on, while
  `config.infrastructure` describes the machine you are planning for (`verify_phase1` warns when they differ).
* `latency p95/p99` read 10 s during a database outage: requests wait for the pool and fall in the top
  bucket. That is correct behaviour, not a bug.

## ML improvements (Phase 2)

```bash
python -m ml.train                 # now also prints + writes the Phase-2 reports (needs the full requirements)
python -m ml.evaluation            # baselines, actual vs predicted, interval coverage for the saved models
python -m ml.drift                 # is the deployed model still accurate on the days since it was trained?
python -m ml.drift --last-days 30 --json --fail-on-drift     # last 30 days; JSON; exit code 2 on drift (cron/CI)
```

Models saved before Phase 2 have no hold-out predictions or interval calibration: retrain once
(`python -m ml.train`). Forecasts from an old model file still work, without intervals (and say so in the notes).

**Baseline comparison.** Every candidate is scored against three driver-free baselines on the same
chronological hold-out: `baseline_last` (last training value), `baseline_mean`, and `baseline_trend`
(a straight line through time). `skill = 1 - model RMSE / best baseline RMSE`: above 0 the model beats the
baseline, and the report flags any model that does not. The trend baseline answers "do users and traffic add
anything beyond time?". Baselines are never used to forecast and are kept out of `metrics_` / `GET /models`.
Output: `models/baseline_comparison.csv`.

**Actual vs predicted.** Hold-out actuals, predictions, error, % error and interval hit/miss for the best
model of each resource: `models/actual_vs_predicted.csv` and `models/actual_vs_predicted.png`
(needs matplotlib; the CSV is written either way).

**Prediction intervals.** Split conformal prediction on the hold-out errors (`ml/uncertainty.py`): distribution-free,
works for every model including ridge and XGBoost. `forecast()` adds `<col>_lower` / `<col>_upper`
(default 90%, `forecasting.intervals.coverage`) for CPU, RAM, network, storage and cost. `interval_coverage.csv` reports
empirical coverage on the second half of the hold-out (calibrate on the first half, score on the second).
Limits, stated plainly:
* Covers **model error given the workload**, not uncertainty in the growth assumption itself.
* Beyond the training range intervals are widened by `1 + extrapolation_widening * (driver/train_max - 1)`. This is a
  **heuristic**, not a calibrated quantity; set it to 0 to switch it off.
* Storage intervals accumulate monthly rate intervals assuming perfectly correlated errors, so they are conservative.
  Cost intervals do not propagate the storage / network forecast errors.
* Hold-out errors come from models trained on 70% of the data, the forecast from models refit on all of it.

**Drift detection** (`ml/drift.py`, thresholds in `config.yaml -> drift`). Compares the days after the training date
with the training period, and answers two separate questions:
* *Performance drift* (decides the status): current RMSE vs hold-out RMSE, bias, and the share of actuals inside the
  90% interval, per resource, using the same extrapolation-safe model the forecast would use.
* *Data drift* (can raise the status to `warning` at most): PSI, KS test and % of days above the training maximum for users
  and traffic. A growing system will trip this by definition; it means "the model is extrapolating", not "the model is wrong".

Status is `ok`, `warning`, `drift`, or `insufficient_data` (fewer than 7 new days: too few for the statistics to mean
anything). On `drift` it recommends retraining. `--last-days N` checks the last N days instead, but the model has already seen
them if they precede the training date, so performance is optimistic (flagged `in_sample`). Thresholds are starting
points, and daily errors are autocorrelated, so the ratios are not p-values.

**Not done in this phase:** (API endpoints for drift / baselines were added in Phase 3 as read-only `/reports/*`; `/models` is unchanged) scheduled drift
checks, automatic retraining, LSTM.

## React dashboard (Phase 3)

A Vite + React 18 + Tailwind CSS single-page app in `frontend/` (Recharts, Axios, React Router, Lucide icons).
It shows only what the API returns - there are no hard-coded metrics or mock ML results.

| Page | Backend it uses |
|------|-----------------|
| Overview Dashboard | `/health`, `/metrics`, `/capacity`, `/config` |
| Infrastructure Monitoring | `/metrics` (polled), `/config` |
| Resource Forecasting | `POST /forecast` (form = the real `ForecastRequest` schema), `/config` |
| Capacity Planning | `/capacity`, `/config` |
| Recommendations | `/recommendations` (`?priority=` filter) |
| ML Model Performance | `/models`, `/reports/baselines`, `/reports/actual-vs-predicted`, `/reports/interval-coverage`, `/reports/training-summary` |

### Run it

Requirements: Node.js 18+ and the backend running on port 8080.

```bash
# terminal 1 (project root)
python -m ml.train               # once: trains the models AND writes models/*.csv reports used by the ML page
python -m ml.evaluation          # (re)writes the baseline / actual-vs-predicted / interval-coverage CSVs
python -m backend.main           # http://127.0.0.1:8080

# terminal 2
cd frontend
npm install
cp .env.example .env             # Windows: copy .env.example .env
npm run dev                      # http://localhost:5173
```

Production build: `npm run build` (output in `frontend/dist`), preview it with `npm run preview` (http://localhost:4173).
Both origins (and `127.0.0.1` variants) are allowed by `api.cors_origins` in `config/config.yaml`. If you serve
the dashboard from another origin, add it there.

### Environment variables (`frontend/.env`, see `.env.example`)

| Variable | Default | Meaning |
|----------|---------|---------|
| `VITE_API_BASE_URL` | `http://127.0.0.1:8080` | FastAPI base URL |
| `VITE_API_TIMEOUT_MS` | `60000` | request timeout |
| `VITE_HEALTH_POLL_MS` | `15000` | how often the API connection indicator calls `/health` |
| `VITE_LIVE_POLL_MS` | `5000` | refresh interval of the Infrastructure Monitoring page |

### What the dashboard is careful about

* **Live vs historical.** Infrastructure Monitoring separates the *planning basis* (historical dataset, labelled
  synthetic or real from the backend's own `data_source` text) from the *live host sample* (the machine running the
  API, via psutil). The live sample is never compared with the planned capacity.
* **Drift.** `insufficient_data` is shown as "drift has NOT been validated" in a neutral style - never as a pass. Drift
  tables are only shown when the backend actually computed them. The check is read-only and does not retrain.
* **Missing reports.** If a `models/*.csv` report does not exist, the page says which file and which command creates it.
* **Intervals.** Prediction-interval bands are drawn only when the forecast contains `<col>_lower/_upper`. A model file
  saved before Phase 2 has none; the page says so.
* **Forecast state.** The last forecast stays in memory while you browse pages; `/capacity` and `/recommendations`
  read the backend's stored copy (`data/last_analysis.json`), so they also work after a reload.

### Dashboard limitations

* No authentication (same as the API). Intended for local / internal use.
* `/reports/drift` is computed on each request and `/reports/*` read files from `models/`; they are only as fresh as the
  last `ml.train` / `ml.evaluation` run.
* No frontend unit-test suite yet; the build and a browser walk-through against the real API were used for verification.
* The sampled live-host chart only holds the samples collected while the page is open (not stored anywhere).

## Production readiness, automation and Docker (Phase 4)

> Status: the Python automation layer is unit-tested. The Docker stack, the FastAPI wiring and the frontend image were
> written but **not run** where this phase was built (no Docker daemon, no network). See `PHASE4_REPORT.md` for exactly what is and is not verified.

### Architecture

```mermaid
flowchart LR
  subgraph Docker network
    shop[shop :8001] --> pg[(PostgreSQL)]
    locust --> shop
    pgx[postgres-exporter] --> pg
    nodex[node-exporter] --> prom
    col[collector :8000] --> prom
    shop --> prom[(Prometheus :9090)]
    pgx --> prom
    auto[automation<br/>python -m ops.scheduler] -->|scrape /query_range| prom
    auto -->|append real rows| data[[data/ + models/ (host bind mounts)]]
    api[api :8080] --> data
    api -->|health, targets| prom
    auto -->|check /health| api
    ui[frontend nginx :3000] -->|/api/*| api
  end
  user((Browser)) --> ui
```

The API never opens a PostgreSQL connection or sees DB credentials; Postgres health is read from the Prometheus `postgres` target.

### Start / stop (single command)

```bash
cd docker
cp .env.example .env            # optional; defaults equal the Phase 1 values
docker compose up --build -d
python ../scripts/smoke_stack.py   # PASS/FAIL per service
docker compose logs -f automation
docker compose down                # keeps volumes.  NEVER add -v: it deletes pgdata (shop DB) and promdata (Prometheus history)
```

Dashboard http://localhost:3000 · API docs http://localhost:8080/docs · Prometheus :9090 · shop :8001 · Locust :8089.
The browser talks to `/api/...` on the dashboard origin; nginx forwards it to `api:8080` (so no CORS is needed in Docker).
`data/` and `models/` are bind-mounted into `api` and `automation`, so trained models and collected history stay on the host; the API hot-reloads a promoted model without a restart.

### Environment variables (override `config/config.yaml`; credentials are never stored in it)

| Variable | Effect |
|---|---|
| `PROMETHEUS_URL` | Prometheus base URL (`http://prometheus:9090` in Docker) |
| `API_URL` | (automation only) API base URL for the API-failure check |
| `API_HOST`, `API_PORT` | bind address of uvicorn when run via `python -m backend.main` |
| `CORS_ORIGINS` | comma-separated allowed browser origins (GET/POST only, no credentials) |
| `RATE_LIMIT_ENABLED`, `RATE_LIMIT_REQUESTS`, `RATE_LIMIT_TRUST_PROXY` | per-client sliding window (POSTs also have `post_requests`, default 20/min); `/health` exempt |
| `LOG_LEVEL`, `LOG_FORMAT` | `json` or `text`; URL credentials are masked, request bodies are never logged |
| `OPS_DB_PATH`, `HISTORY_PATH`, `MODELS_DIR` | locations of the alert/job SQLite DB, history CSV and models |
| `POSTGRES_USER/PASSWORD/DB` | compose-level (docker/.env). Changing the password does not change an existing `pgdata` volume |

### Automated pipelines (`python -m ops.scheduler`, one process, intervals in `config.yaml → automation`)

| Job | Default | What it does |
|---|---|---|
| ingest | 15 min | Pulls hourly CPU/RAM/disk/network/app metrics from Prometheus, de-duplicates by timestamp, tags rows `source=prometheus`. Prometheus down or a metric empty → run recorded as `failed`/`partial` with the metric names; **no synthetic rows are ever written**. Catch-up capped at 72 h per run |
| drift | 6 h | Runs the Phase 2 drift detector on real data, stores every report (history), raises drift alerts. If the monitored data is synthetic or there are fewer than `drift.min_days` new real days, status stays `insufficient_data` and `production_validated` is false |
| alerts | 5 min | Evaluates thresholds, capacity exhaustion, drift, stale ingestion, dependency and API failures |
| ml | 24 h | Retrains **only** when the real history has ≥ `history.min_real_days` complete days and ≥ 7 new real days since the active model. Candidate is staged as `models/versions/vNNNN`; promoted only if it beats the best baseline and is not worse than the active model on hold-out days neither has seen (per-resource limit 25 %, mean RMSE ratio ≤ 1.05). The previous model is kept; rollback is `ModelRegistry.rollback()`; rejected candidates are recorded with reasons |

One-off runs: `python -m ops.scheduler --once ingest|drift|alerts|ml|all`.

### Alerts

Severities `critical > high > medium > low`. Identical alerts are de-duplicated by fingerprint (one row, with an occurrence counter); a worse severity re-opens an acknowledged alert; alerts clear automatically when the condition ends. Acknowledge with `POST /alerts/{id}/acknowledge`.

| Category | Rule (thresholds in `config.yaml`) |
|---|---|
| threshold | CPU / RAM / storage / network peak vs the `thresholds` bands → medium/high/critical |
| capacity | projected threshold crossing within 1 month → critical, within 3 → high, later → medium (a projection, not a measured shortage) |
| drift | `drift` → high, `warning` → medium, `insufficient_data` → low (informational) |
| ingestion | ≥ 3 consecutive failed runs → high; no real data for `stale_data_hours` (6) → medium |
| dependency / api | Prometheus, exporter, models, API unreachable → high / critical |

### New API endpoints

`GET /alerts`, `GET /alerts/summary`, `POST /alerts/{id}/acknowledge`, `GET /drift/history`, `GET /pipeline/runs`, `GET /models/versions`, `GET /health/dependencies`, `GET /capacity/projection` (see `backend/ops_api.py`). Capacity projection returns threshold-crossing dates, scale-up vs scale-out advice with reasoning, and a cost projection that uses **placeholder unit prices** from `config.yaml → cost`; replace them with your own.

### Troubleshooting

| Symptom | Check |
|---|---|
| `automation` restarting | it exits 1 if the API is not ready within `API_WAIT_TIMEOUT` (900 s); check `docker compose logs api` and `curl localhost:8080/ready` |
| Dashboard shows "API unreachable" | `docker compose logs api`; the `api` healthcheck needs ~40 s while models load |
| `/health` says `degraded` | models not loaded: run `python -m ml.train` (host) – the API hot-reloads |
| Ingest runs `failed` | `GET /pipeline/runs?job=ingest`; Prometheus URL / targets at :9090/targets |
| Drift stays `insufficient_data` | expected until ≥ `min_real_days` of real data exist; it is not a pass |
| ML job says "not enough real data" | same; the pipeline refuses to train on synthetic data |
| 429 responses | rate limit; raise `RATE_LIMIT_REQUESTS` or set `RATE_LIMIT_TRUST_PROXY=true` behind a proxy |
| Lost Prometheus/DB data | someone ran `down -v`; volumes are not recreated from anywhere |

### Known unresolved issue (from Phase 1)

Under load the sample shop returned **149 HTTP 500** responses out of 2,983 (`phase1_run_artifacts/verify2.json`). The cause has **not** been diagnosed and nothing in Phase 4 fixes it. Unverified hypotheses to test: connection-pool exhaustion (`DB_POOL_MAX` 10), a database error not mapped to a 4xx in `sample_app/main.py`, or a deadlock/lock contention in checkout. Reproduce with Locust and read `docker compose logs shop` for the traceback.

## Using real data instead of synthetic data

Run the collector for a while (`data/live_metrics.csv` grows), then produce a file with the
columns listed in `ml/dataset_generator.py::DATASET_COLUMNS` (hourly aggregation, plus a
`users` column from your application) and pass it to `load_historical(path)`.

## Project layout

```
config/           config.yaml + loader
monitoring/       collector.py (psutil -> Prometheus/CSV), prometheus.yml
ml/               dataset_generator.py, workload.py, preprocessing.py, models.py,
                  forecaster.py, train.py, forecast.py, pipeline.py, analyze.py
recommendations/  capacity.py (analysis + bottlenecks), engine.py (rule-based recommendations)
backend/          main.py (FastAPI routes), service.py (state + logic), schemas.py (request/response models),
                  reports.py (read-only /reports/* and /config endpoints, Phase 3)
data/             historical_metrics.csv (generated)
models/           forecaster.joblib + evaluation.csv (generated by ml.train)
tests/            pytest suite
sample_app/       FastAPI e-commerce app + SQL schema (Phase 1 real workload)
loadtest/         locustfile.py
docker/           docker-compose.yml, Dockerfiles, prometheus.docker.yml
frontend/         React dashboard (Vite + Tailwind + Recharts): src/api, src/pages, src/components
notebooks/        (upcoming phases)
```
