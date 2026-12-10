# HTTP API (JSON, served by `python run.py`)
Open without a key: `GET /api/status`, `GET /api/version`. All other `/api/*` need `X-API-Key` when a key is configured.
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/info` | model, thresholds, feature ranges, limitations, external-validation record |
| GET | `/api/metrics` | `evaluation.json` from training (held-out metrics, curves) |
| GET | `/api/insights`, `/api/distributions`, `/api/examples` | class separation; per-feature class histograms; real held-out examples |
| GET | `/api/research` | `research_out/results.json`, or `{"available": false}` |
| POST | `/api/predict` | `{"features": {30 values}}` to class, probabilities, conformal set, flags |
| POST | `/api/explain` | same plus Monte-Carlo Shapley contributions (additive, deterministic) |
| POST | `/api/curve` | `{"features": {...}, "feature": "radius_worst"}` to what-if curve and first threshold crossing |
| POST | `/api/batch` | `{"rows": [ {...}, ... ]}` up to 500; bad rows reported, never repaired |
Validation is strict: all 30 features, finite numbers >= 0, no unknown fields, no strings or booleans; invalid input returns 422 with a reason. POSTs are rate limited (default 600/min per client); 429 includes `Retry-After`.
