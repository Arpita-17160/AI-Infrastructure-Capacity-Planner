# Phase 4 Report – Production readiness, automation and integration

**Honest summary:** the Python automation/alerting/projection layer is implemented and unit-tested (57 new tests + 7 static Docker tests pass). The Docker stack, the FastAPI wiring and the frontend image are written but **were not executed** (build environment had no Docker daemon, no network, and no fastapi/httpx/xgboost/prophet). Nothing here claims production readiness.

## Test results (run in the build sandbox)
| Suite | Result |
|---|---|
| Existing tests, same environment as before Phase 4 | 120 pass / 16 fail – identical 16 failures (xgboost/prophet not installed) → no regression seen |
| New: reliability 12, alerts 12, automation 15, monitoring 12, projection 6, Docker static 7 | 64 pass |
| Whole runnable suite | **184 passed, 16 failed (environmental), 3 skipped** |
| `tests/test_api.py`, `test_reports_api.py`, `test_app_metrics_init.py` (the existing API tests) and new `tests/test_phase4_api.py` | **NOT RUN** (fastapi/httpx missing). Run them with full requirements |
| Docker startup, service-outage, frontend build, Playwright e2e, Prometheus/Postgres integration | **NOT RUN / not written** |
| `npm audit` (four vulnerabilities) | **NOT inspected** (no network). Run `cd frontend && npm audit` then `npm audit --omit=dev`; only apply non-breaking `npm audit fix` after reading each advisory; do not use `--force` blindly |

The "193 existing backend tests" requirement could therefore not be confirmed end-to-end: `backend/main.py` was edited (middleware, router, logging) without being run.

## What was built
1. **Docker** – new `api`, `automation`, `frontend` services (`docker/Dockerfile.api`, `frontend/Dockerfile`, `frontend/nginx.conf`, `docker/.env.example`); all Phase 1 services, `pgdata`/`promdata` volumes and default `shop/shop` credentials unchanged; credentials now parametrised; `data/` and `models/` bind-mounted. Compose YAML parses and static tests pass; never started.
2. **Ingestion** (`ops/ingest_job.py`) – dedupe, partial/failed handling, empty-metric names, no synthetic fill, run history.
3. **ML pipeline** (`ops/ml_pipeline.py`, `ops/registry.py`) – gated retrain, baselines, hold-out comparison with the active model, versioning, rollback, rejected candidates recorded. With only ~11 real hours collected it will (correctly) refuse to train.
4. **Drift monitoring** (`ops/drift_monitor.py`) – history stored; `insufficient_data` kept for synthetic/too-little data; `production_validated` only for real out-of-sample data.
5. **Alerting** (`ops/alerts.py`, `ops/store.py`) – 4 severities, history, acknowledgement, fingerprint dedupe, auto-resolve.
6. **Capacity planning** (`recommendations/projection.py`) – crossing dates, trend from actual history, scale-up/out with reasoning, cost projection (**placeholder prices**).
7. **Reliability/security** – JSON logging with secret masking, request IDs, rate limiting (CORS headers also on 429), env config, Pydantic validation on the only new write endpoint, dependency health endpoint, CORS review (GET/POST, no credentials, explicit origins, env-configurable), hot model reload.
8. **Docs** – README section "Production readiness, automation and Docker (Phase 4)" (diagram, env vars, pipelines, alert/drift tables, troubleshooting).

## Not done / limitations
- No Alerts page in the React dashboard (endpoints exist; UI not built, frontend not built or tested).
- Thresholds/alerts evaluate stored (historical) metrics, not a live feed.
- Real-data validation impossible yet: only ~11 real hours exist; models and drift remain `insufficient_data`.
- The API Docker image installs xgboost/prophet (large, slow first build).
- The scheduler is a single process with no leader election; run one `automation` container.
- SQLite ops store is single-host.
- Authentication is not implemented: the acknowledge endpoint and API are open to anyone who can reach the port. Do not expose to the internet.
- **Unresolved Phase 1 HTTP 500s** (149 of 2,983 requests in `phase1_run_artifacts/verify2.json`): not diagnosed or fixed; hypotheses are in the README.

## Exact commands
```bash
# Python tests (full requirements installed)
pip install -r requirements.txt && python -m pytest -q
# Stack
cd docker && cp .env.example .env && docker compose up --build -d && python ../scripts/smoke_stack.py
# Automation one-shots (host)
python -m ops.scheduler --once all
# Frontend
cd frontend && npm ci && npm run build && npm audit
```


---
# Corrections round (final verification attempt)

**Environment limits that applied to this round:** this sandbox had a Docker CLI and I could start `dockerd`, but there were no local images and package installs (pip/npm) are disabled for this session, so I did **not** install dependencies, run `npm ci`, or build any image. Nothing in items 3, 4 and 5 of the request that needs those could be executed. They are **not verified**.

## Done and verified (executed)
| Item | Change | Evidence |
|---|---|---|
| Startup race | Only the API may create the initial model. `PlannerService(bootstrap=False)` (used by automation) only loads, never trains. `get_forecaster` trains under a cross-process file lock (`ops/locks.py`, `models/.train.lock`) and re-checks for the file after acquiring it; `ResourceForecaster.save` writes via temp file + atomic rename; registry promote/rollback take the same lock | `tests/test_phase4_startup.py` (7 tests): two real processes are serialised by the lock, lock timeout, trains once under concurrency, bootstrap=False writes nothing |
| Readiness | New `GET /ready` (200 only when models are loaded, else 503; exempt from rate limiting). Automation calls `wait_for_api` (polls `/ready`, exits 1 on timeout so Docker restarts it) | `wait_for_api` unit tests (success after 503s, timeout, correct URL). The `/ready` route itself is **not executed** (no fastapi) |
| Compose | `api` healthcheck uses `/ready` (start_period 120 s, restart unless-stopped); `automation` `depends_on: api: service_healthy`, heartbeat-file healthcheck; `frontend` waits for healthy API, healthcheck via nginx `/api/ready` | YAML parses and static tests pass. **Never started** |
| Alerts page | `frontend/src/pages/Alerts.jsx`, route `/alerts`, sidebar entry, API calls `getAlerts`, `getAlertSummary`, `acknowledgeAlert` against the real endpoints. Active/History toggle, severity filter, timestamps, occurrence counts, acknowledge button with error display, 30 s polling, no mock data | Files parse as valid JSX (prettier). **Not built, not rendered, not clicked** |

## Test results (this sandbox, no fastapi/xgboost/prophet)
* Runnable suite: **191 passed, 16 failed, 3 skipped.** The 16 failures are the same pre-existing xgboost/prophet `ModuleNotFoundError` failures in `tests/test_forecasting.py`; no new failures.
* New Phase 4 tests (reliability, alerts, automation, monitoring, projection, Docker static, startup): all pass.
* Collection errors, **not run**: `tests/test_api.py`, `tests/test_reports_api.py`, `tests/test_app_metrics_init.py` (fastapi missing). `tests/test_phase4_api.py` is skipped for the same reason. So the new API router, `/ready`, rate-limit middleware and CORS-on-429 behaviour are **unverified**, and the claim that the 193 original tests still pass is **unverified**.

## Not verified (must be run by you with network access)
1. `pip install -r requirements.txt && python -m pytest -q` (all backend tests, API router and middleware).
2. `cd docker && docker compose build && docker compose up -d`, then `python ../scripts/smoke_stack.py`; check `docker compose ps` shows api healthy before automation starts.
3. Outage/recovery: `docker compose stop prometheus` (expect dependency alert, ingest failures recorded, no data loss), `docker compose start prometheus` (alerts auto-resolve); same for `api` (automation alert) and `postgres` (shop 503; volumes `pgdata`/`promdata` must remain: use `stop`/`start`, never `down -v`).
4. `cd frontend && npm ci && npm run build`, click through every page including `/alerts`, and check requests via `http://localhost:3000/api/...`.
5. `npm audit` for the four vulnerabilities (not inspected).
6. Model promotion/rollback and "insufficient real data never promotes" are covered only by unit tests on the registry/pipeline code (see `tests/test_phase4_automation.py`); they were not run against a live Prometheus or the Docker stack.

## Remaining limitations
Unchanged from above: unresolved Phase 1 HTTP 500s (not diagnosed), only ~11 real hours of data so models/drift stay `insufficient_data`, placeholder cost prices, no API authentication, single scheduler instance, and the file lock is POSIX-only (no-op on Windows hosts; containers are Linux).

---
# UI fix round (alerts table, drift page removal)
* **Alerts table overlap:** cause was the shared `Table` cells being `whitespace-nowrap`, so the long alert text spilled over the First seen / Last seen / Occurrences columns. Now every Alerts column has a minimum width, the description column wraps (`break-words`, 20-32 rem), timestamps are two-line (date over time), and the table scrolls horizontally (`overflow-x-auto`) on narrow screens. `Table` gained optional per-column `cellClass`/`headClass`.
* **Drift Monitoring removed from the dashboard:** page file, route, sidebar entry and the `getDrift` client function are deleted. The backend drift job, `/drift/history`, `/reports/drift` and drift alerts are **kept** because the alerting and ML pipelines depend on them; say if you want those removed too.
* **Verification:** changed files parse as valid JSX. The frontend was **not built or viewed in a browser** (no `npm ci` here), so the layout fix is unconfirmed visually; run `cd frontend && npm ci && npm run build` and check `/alerts`.
