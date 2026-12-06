# Honest status

## Implemented (code present)
ML pipeline incl. nested CV, calibration with in-fold tuning, threshold policy (configurable) + trade-off, conformal sets, leakage guards, MLflow (optional),
external-validation tooling, SHAP global + per-prediction (cached, locked), FastAPI (auth key, rate limit, headers, metrics), Alembic migration, React UI
(waterfall, trade-off chart, conformal, external-validation status), frontend + backend + ML tests, Docker, prod compose with HTTPS, Render/Vercel configs, CI, notebook, docs.

## Executed in the authoring sandbox (no network)
ML modules + 19 ML tests (via a manual runner), data acquisition fallback path, EDA, fast training, predictor, input validation, conformal, leakage tests.

## Written but NOT executed anywhere by the author (sandbox lacked fastapi, shap, sqlalchemy, alembic, pytest, npm registry, docker)
Backend + its tests, Alembic run, the whole interactive Workspace UI (sliders, radar, live prediction) and its tests, SHAP code paths, frontend build/typecheck/tests, Docker builds, CI workflow, Playwright script, MLflow logging.
Expect small first-run fixes.

## Cannot be completed by code alone
- Official UCI data was never downloaded here: no real results exist until you run `make pipeline`.
- External validation: needs a real independent compatible dataset; tooling is ready, no data was evaluated.
- Clinical readiness: requires prospective multi-site validation and regulatory review.
- Screenshots / lockfiles: need a networked machine (`make screenshots`, `make lock`).
- Ruff format/style rules are not enforced (only correctness rules F/B/E9).
