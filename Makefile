.PHONY: data eda train explain pipeline test lint api web migrate lock mlflow-ui external screenshots
data:      ; python -m ml.data.acquire
eda:       ; python -m ml.data.eda
train:     ; python -m ml.training.train
explain:   ; python -m ml.explainability.explain_global
pipeline:  data eda train explain
track:     ; python -m ml.training.train --mlflow
mlflow-ui: ; mlflow ui --backend-store-uri file:./mlruns
lint:      ; ruff check .
test:      lint ; pytest -q && cd frontend && npm run typecheck && npm test
migrate:   ; alembic upgrade head
api:       ; uvicorn backend.app.main:app --reload --port 8000
web:       ; cd frontend && npm install && npm run dev
# Freeze exact, reproducible dependency sets (run once on a networked machine, then commit the lockfiles).
lock:      ; pip install pip-tools && pip-compile --generate-hashes -o requirements.lock requirements.txt && cd frontend && npm install --package-lock-only
# Needs a genuinely independent, schema-compatible CSV (see docs/DATASET.md):  make external CSV=other.csv SRC="Site X 2024"
external:  ; python -m ml.evaluation.external_validate --csv $(CSV) --source "$(SRC)" --independent-confirmed
screenshots: ; python scripts/capture_screenshots.py
