#!/bin/sh
set -e
# Apply migrations (idempotent), then start the API. The model is only LOADED, never trained, here.
alembic upgrade head
exec uvicorn backend.app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
