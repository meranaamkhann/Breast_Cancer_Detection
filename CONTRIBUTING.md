# Contributing
1. `pip install -r requirements.txt`; `make pipeline` to build artifacts; `make test`.
2. Keep ML logic in `ml/`, HTTP in `backend/`, UI in `frontend/`. Never fit preprocessing outside a Pipeline.
3. Never report a metric that is not produced by the pipeline; never tune on the test set.
4. Preserve the research-only disclaimer everywhere results are shown.
