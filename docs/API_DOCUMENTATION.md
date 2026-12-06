# API (also served interactively at `/docs`)

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/predict` | 30 measurements (strict floats >= 0, all required, unknown fields rejected) -> class, probabilities, uncertainty flags, SHAP contributions |
| GET | `/api/v1/health` | App, model and DB health |
| GET | `/api/v1/model/info` | Name, version, dataset provenance, features, limitations |
| GET | `/api/v1/model/metrics` | The saved `evaluation.json` verbatim |
| GET | `/api/v1/model/explainability` | Global SHAP + permutation importance (after `make explain`) |
| GET | `/api/v1/explanations/{id}` | Stored explanation (404 unless `STORE_PREDICTIONS=true`) |
| GET | `/api/v1/model/external-validation` | Saved external-validation report, or 404 if none was performed |
| GET | `/metrics` | Prometheus text metrics (internal; not proxied publicly) |
| GET | `/api/v1/predictions` | Recent stored predictions (opt-in) |

Invalid input returns **422** `{"error":"invalid_input","details":[{field,message,type}]}`; values are never defaulted or coerced from strings.
Every prediction response includes the research-only disclaimer. No patient identifiers are accepted or stored.

**Options & hardening:** `POST /predict?explain=false` skips SHAP; explanations are cached per identical input and serialised by a lock.
`API_KEY` (optional, header `X-API-Key`) protects predict/history/explanations for service-to-service use - never embed it in a public SPA; use an
identity-aware proxy for browser access. Per-IP sliding-window rate limit on `/predict` (`RATE_LIMIT_PER_MIN`, 429 + `Retry-After`; per-process,
use an edge limiter for multi-replica). Responses carry security headers and `X-Request-ID`. Predict responses include a `conformal` block with the prediction set.
