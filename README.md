# OncoPredict - explainable breast-tumour malignancy risk assessment (research prototype)

> This application is an educational and research prototype. It has not been validated for clinical use and must not be used to diagnose, rule out, or make treatment decisions about breast cancer. Results require interpretation by qualified healthcare professionals.

An end-to-end ML system on the Wisconsin Diagnostic Breast Cancer (WDBC) data: leak-free nested-CV model comparison, calibration (none / Platt / isotonic),
a sensitivity-oriented threshold chosen on training data, bootstrap CIs, conformal prediction sets, SHAP (waterfall + global) and permutation importance,
OOD heuristics, optional MLflow tracking, FastAPI + PostgreSQL (Alembic) backend, React/TypeScript/Tailwind frontend, Docker, CI.

**No performance numbers are written in this README on purpose.** Run the pipeline and read `artifacts/evaluation.json` or the app's Performance page.
Status and verification limits: [TODO.md](TODO.md).

## Architecture
```mermaid
flowchart LR
  UCI[(UCI wdbc.data)] -->|ml.data.acquire| RAW[data/raw + PROVENANCE.json]
  RAW --> PROC[data/processed/wdbc.csv]
  PROC --> EDA[ml.data.eda]
  PROC --> TRAIN[ml.training.train]
  TRAIN --> ART[(artifacts: model.joblib, metadata.json, evaluation.json)]
  ART --> SHAPG[ml.explainability.explain_global]
  ART --> API[FastAPI]
  API <--> PG[(PostgreSQL via Alembic, opt-in history)]
  UI[React + TS + Tailwind] -->|/api/v1| API
  EXT[independent CSV] -->|ml.evaluation.external_validate| ART
```

## Model pipeline
```mermaid
flowchart TD
  D[569 rows] --> S{{Stratified 80/20 split}}
  S -->|test: untouched| T[Final one-shot evaluation + bootstrap CI]
  S -->|train| N[Nested CV: 5 outer x 3 inner grid search, scaler inside Pipeline]
  N --> R[Pre-declared selection rule: AUC within 0.005, then sensitivity, then Brier]
  R --> C[Calibration compare: none / sigmoid / isotonic - out-of-fold, tuning inside folds]
  C --> TH[Threshold: highest t<=0.5 with OOF sensitivity >= target]
  C --> CF[Class-conditional conformal cut-offs]
  TH --> F[Final model fit on train]
  CF --> F
  F --> T
```

## Quick start (local)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make pipeline          # data -> EDA -> train/evaluate -> SHAP   (several minutes)
make test              # ruff + pytest + frontend typecheck/tests
make api               # http://localhost:8000/docs
make web               # http://localhost:5173  (Node 22)
```
If the UCI download is blocked, put `wdbc.data` in `data/raw/` or use `python -m ml.data.acquire --allow-sklearn-fallback` (recorded in provenance).
Optional: `make track && make mlflow-ui`; reproducible installs: `make lock` once, then commit `requirements.lock` and `frontend/package-lock.json`.

## The interface
Tabs: **Overview** (model, dataset, verified held-out metrics, limitations) - **Workspace** - **Explainability** - **Performance**.
The Workspace is the interactive core: a navy sidebar with a slider *and* exact-entry box for each of the 30 measurements (tabs for mean / std. error / worst;
ranges and starting values come from the training data via `/api/v1/model/info`), a three-series radar profile, live debounced predictions, and a
result panel with the calibrated model estimate, conformal prediction set and input-quality flags. SHAP waterfalls are computed on demand.
Invalid typed values pause predictions and are never auto-filled. Results are always labelled as model output, not diagnosis.

## Docker / deployment
```bash
make pipeline && cp .env.example .env
docker compose up --build                       # UI :8080, API :8000/docs (migrations run at container start)
DOMAIN=... POSTGRES_PASSWORD=... docker compose -f docker-compose.prod.yml up -d --build   # HTTPS via Caddy
```
Managed hosting: `render.yaml` (API + Postgres + static site) and `frontend/vercel.json`; set `VITE_API_BASE` and `CORS_ORIGINS`.
Commit the trained artifacts for image-baked deploys (`git add -f artifacts/model.joblib artifacts/*.json artifacts/figures`).

## Safety, privacy, security
No identifiers are accepted or stored; history is off by default; strict input validation (no defaults/coercion); optional API key, rate limiting,
security headers, Prometheus metrics (`/metrics`, internal). Putting this on the public internet still needs authentication/SSO, TLS (provided by the prod compose), monitoring and legal/regulatory review.

## Docs
[DATASET](docs/DATASET.md) - [METHODOLOGY](docs/METHODOLOGY.md) - [MODEL_CARD](docs/MODEL_CARD.md) - [API](docs/API_DOCUMENTATION.md) - [CONTRIBUTING](CONTRIBUTING.md) - notebook: `notebooks/01_walkthrough.ipynb`.
Screenshots: run `make screenshots` (needs the stack running + Playwright) to generate real UI captures and `docs/SCREENSHOTS.md`.

## Limitations & responsible AI
Small historical single-source dataset; **no independent external validation was performed** (tooling provided, see DATASET.md); possible demographic bias and
distribution shift; conformal guarantees are approximate and void under shift; OOD flags are heuristic; a "benign" output never rules out cancer and a "malignant" output never confirms it.
Clinical use would require multi-site prospective validation and regulatory review - not done and not claimed.
