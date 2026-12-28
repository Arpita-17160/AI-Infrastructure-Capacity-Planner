# Phase 3 report - React dashboard

## Files created
- `backend/reports.py` - read-only `/reports/*` (baselines, actual-vs-predicted, interval coverage, training summary, drift, status) and `/config`
- `tests/test_reports_api.py` - 7 tests for the new endpoints
- `frontend/` - package.json (+lock), vite/tailwind/postcss config, `.env.example`, `.gitignore`, `index.html`, `public/favicon.svg`
- `frontend/src/`: `api/{client,endpoints}.js`, `hooks/useApi.js`, `lib/format.js`, `context/ForecastContext.jsx`,
  `components/{ui,shared,charts,Layout}.jsx`, `pages/{Overview,Infrastructure,Forecasting,CapacityPlanning,Recommendations,ModelPerformance,DriftMonitoring}.jsx`, `App.jsx`, `main.jsx`, `index.css`
- `PHASE3_REPORT.md` (this file)

## Files modified
- `backend/main.py` - includes the two new routers (3 lines + docstring)
- `config/config.yaml` - 3 extra CORS origins (127.0.0.1:5173, localhost:4173, 127.0.0.1:4173)
- `README.md` - roadmap, API table, dashboard setup/env/limitations
- `.gitignore` - `frontend/dist/`, `.pytest_cache/`
- `frontend/.gitkeep` removed (folder is no longer empty)

## Not touched
`models/` and `data/` are byte-identical to the uploaded zip. No existing test, Docker file, ML module or schema was changed.

## Run
    python -m ml.train && python -m ml.evaluation     # report CSVs for the ML page
    python -m backend.main                            # :8080
    cd frontend && npm install && cp .env.example .env && npm run dev   # :5173

## Verification performed
- Backend: `python -m pytest` -> 193 passed (186 existing + 7 new)
- Frontend: `npm run build` succeeds (code-split, no warnings)
- Browser walk-through (Chromium via Playwright) against the real API, trained in a scratch copy: all 7 pages render, form validation, real POST /forecast with
  prediction intervals, forecast persists across navigation, recommendation priority filter, mobile width has no horizontal scroll, 0 console errors, 0 failed requests
- Backend-offline state: banner, status pill and per-section error + retry verified

## Limitations
- `models/` in the zip has no baseline/actual-vs-predicted/interval-coverage CSVs and no `forecaster.joblib` (gitignored). The ML page shows "not available + command" until you run `ml.train` / `ml.evaluation`.
- With the bundled data, drift correctly reports `insufficient_data` (0 complete real days after training; 11 real hourly rows stored). Drift tables with actual statistics could only be exercised by the backend unit tests path, not by real production data.
- No frontend unit tests; no authentication; Docker compose does not yet include the frontend; the Python `actual_vs_predicted.png` is not displayed (the CSV is charted instead).
