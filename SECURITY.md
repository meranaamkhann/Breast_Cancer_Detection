# Security notes
CellSight is a research tool intended for a local machine or a trusted network. By default it listens on 127.0.0.1 only.
- **Exposure:** if you use `--host 0.0.0.0` (or Docker), set `--api-key`/`CELLSIGHT_API_KEY` and put the app behind an HTTPS reverse proxy; the built-in server has no TLS and no user accounts.
- **Model files:** `model.joblib` is a pickle. The app verifies its SHA-256 against `metadata.json` before loading and refuses a mismatch, but never load model files from untrusted sources.
- **Privacy:** no patient identifiers are accepted or stored server-side. Saved cases live only in the browser's local storage. Do not enter real patient data into a deployment that has not had an appropriate privacy and ethics review.
- **Limits:** request size, batch size (500 rows) and per-client request rate are capped. Report vulnerabilities privately to the maintainers.
