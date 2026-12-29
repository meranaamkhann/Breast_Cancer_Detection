"""CellSight server: standard library only (+ the ml package). One process serves the UI and the JSON API.
It can start BEFORE a model exists: a background thread downloads the data and trains, and /api/status reports progress."""
from __future__ import annotations

import hmac
import json
import math
import os
import platform
import threading
import time
import traceback
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from app import __version__
from ml.features import BASE_FEATURES, DESCRIPTIONS, DISCLAIMER, FEATURES
from ml.inference.predictor import ArtifactError, InputError, Predictor

ROOT = Path(__file__).resolve().parent.parent
MAX_BODY = 64 * 1024
MAX_BATCH_BODY = 2 * 1024 * 1024
MAX_BATCH_ROWS = 500
LIMITATIONS = [
    "Research/educational demo; not clinically validated; not a medical device.",
    "Trained on one small (569-sample) historical dataset; no independent external validation.",
    "A 'benign' output does not rule out cancer; a 'malignant' output does not confirm it.",
    "Estimates may not transfer to other populations, scanners or imaging pipelines.",
]


class Engine:
    """Owns the loaded model and the (optional) background bootstrap."""

    def __init__(self, artifact_dir="artifacts", data_dir="data", full=False, allow_fallback=True, research_dir="research_out",
                 api_key=None, rate_limit_per_min=None):
        self.artifact_dir, self.data_dir, self.full, self.allow_fallback = Path(artifact_dir), Path(data_dir), full, allow_fallback
        self.research_dir = Path(research_dir)
        self.api_key = os.getenv("CELLSIGHT_API_KEY", "") if api_key is None else api_key
        self.rate_limit = int(os.getenv("CELLSIGHT_RATE_LIMIT", "600")) if rate_limit_per_min is None else rate_limit_per_min
        self._hits, self._hits_lock = defaultdict(deque), threading.Lock()
        self.predictor: Predictor | None = None
        self.state, self.message, self.steps, self.error = "starting", "Starting…", [], None
        self.lock = threading.Lock()

    def log(self, msg: str):
        with self.lock:
            self.message = msg
            self.steps.append({"t": round(time.time(), 1), "msg": msg})
            self.steps = self.steps[-40:]
        print(f"[cellsight] {msg}", flush=True)

    def try_load(self) -> bool:
        try:
            self.predictor = Predictor(self.artifact_dir)
            self.state, self.message = "ready", "Model ready"
            return True
        except ArtifactError:
            return False

    def bootstrap(self, force=False):
        if not force and self.try_load():
            return
        threading.Thread(target=self._train, daemon=True).start()

    def _train(self):
        try:
            from ml.data.acquire import acquire
            from ml.training.train import run

            self.state = "data"
            self.log("Fetching the Wisconsin breast-cancer dataset…")
            csv = self.data_dir / "processed" / "wdbc.csv"
            prov = acquire(self.data_dir / "raw", csv, self.allow_fallback, log=self.log)
            self.log(f"Data ready: {prov['source']}")
            self.state = "training"
            run(csv, self.artifact_dir, fast=not self.full, progress=self.log)
            if not self.try_load():
                raise RuntimeError("Training finished but the model could not be loaded")
            self.log("Model ready")
        except Exception as exc:  # surfaced in the UI
            traceback.print_exc()
            self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
            self.message = self.error

    # ---- payloads ----
    def status(self) -> dict:
        return {"state": self.state, "ready": self.predictor is not None, "message": self.message,
                "steps": self.steps[-8:], "error": self.error,
                "mode": "full" if self.full else "quick"}

    def info(self) -> dict:
        m = self.predictor.metadata
        o = m["ood_stats"]
        prov = m.get("dataset_provenance", {})
        ev_path = self.artifact_dir / "external_validation.json"
        return {
            "product": "CellSight", "model_name": m["selected_model"], "model_version": m["model_version"],
            "mode": self.predictor.evaluation.get("mode", "unknown"), "calibration_method": m["calibration_method"],
            "decision_threshold": m["decision_threshold"], "threshold_policy": m["threshold_policy"],
            "data_source": prov.get("source", "unknown"), "data_official": bool(prov.get("official")),
            "n_train": m["n_train"], "training_data_sha256": m["training_data_sha256"],
            "feature_ranges": {f: {"min": o["min"][i], "max": o["max"][i], "mean": o["mean"][i]} for i, f in enumerate(FEATURES)},
            "base_features": [{"key": b, "label": b.replace("_", " "), "description": DESCRIPTIONS[b]} for b in BASE_FEATURES],
            "limitations": LIMITATIONS, "disclaimer": DISCLAIMER,
            "external_validation": json.loads(ev_path.read_text()) if ev_path.exists() else None,
        }

    def distributions(self):
        """Per-feature class histograms (training split only) for the measurement rulers. Cached."""
        if getattr(self, "_dist", None) is not None:
            return self._dist
        csv = self.data_dir / "processed" / "wdbc.csv"
        if not csv.exists():
            return None
        import numpy as np

        from ml.data.loader import load_processed, split_data
        from ml.features import TARGET

        X, _, y, _ = split_data(load_processed(csv))
        out = {}
        for f in FEATURES:
            top = float(X[f].max())
            edges = np.linspace(0, top, 25)
            h = {}
            for k, lab in ((0, "benign"), (1, "malignant")):
                v = X.loc[y == k, f].to_numpy()
                h[lab] = (np.histogram(v, bins=edges)[0] / max(len(v), 1)).round(4).tolist()
                h[lab + "_median"] = float(np.median(v))
                h[lab + "_p10"], h[lab + "_p90"] = float(np.percentile(v, 10)), float(np.percentile(v, 90))
            out[f] = {"max": top, **h}
        self._dist = {"n_train": int(len(y)), "features": out}
        return self._dist

    def allow(self, ip: str) -> int | None:
        """Per-client sliding-window limit for POSTs. Returns seconds to wait, or None if allowed."""
        if self.rate_limit <= 0:
            return None
        now = time.monotonic()
        with self._hits_lock:
            q = self._hits[ip]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.rate_limit:
                return max(1, int(60 - (now - q[0])))
            q.append(now)
        return None

    def authorised(self, headers) -> bool:
        return not self.api_key or hmac.compare_digest((headers.get("X-API-Key") or "").encode(), self.api_key.encode())

    def research(self):
        p = self.research_dir / "results.json"
        return json.loads(p.read_text()) if p.exists() else None

    def version(self) -> dict:
        return {"product": "CellSight", "version": __version__, "model_version": self.predictor.version if self.predictor else None,
                "python": platform.python_version(), "auth_required": bool(self.api_key)}

    def read_json(self, name: str):
        p = self.artifact_dir / name
        return json.loads(p.read_text()) if p.exists() else None


def validate_features(body) -> dict:
    """Strict: all 30 features, finite numbers >= 0, nothing else. Never defaults or coerces."""
    if not isinstance(body, dict) or not isinstance(body.get("features"), dict):
        raise InputError("Body must be a JSON object with a 'features' object")
    feats, problems = body["features"], []
    extra = sorted(set(feats) - set(FEATURES))
    if extra:
        problems.append(f"Unknown fields: {extra}")
    for f in FEATURES:
        v = feats.get(f)
        if f not in feats:
            problems.append(f"{f}: missing")
        elif isinstance(v, bool) or not isinstance(v, (int, float)):
            problems.append(f"{f}: must be a number")
        elif abs(v) > 1e12:  # also keeps huge JSON integers from overflowing float conversion
            problems.append(f"{f}: implausibly large")
        elif not math.isfinite(v):
            problems.append(f"{f}: must be finite")
        elif v < 0:
            problems.append(f"{f}: must be >= 0")
    if problems:
        raise InputError("; ".join(problems[:6]) + (f" (+{len(problems) - 6} more)" if len(problems) > 6 else ""))
    return {f: float(feats[f]) for f in FEATURES}


def run_batch(engine: Engine, body) -> dict:
    """Validate every row independently (bad rows are reported, never repaired) and score the good ones in one call."""
    rows = body.get("rows") if isinstance(body, dict) else None
    if not isinstance(rows, list) or not rows:
        raise InputError("Body must be {\"rows\": [ {feature: value, ...}, ... ]}")
    if len(rows) > MAX_BATCH_ROWS:
        raise InputError(f"At most {MAX_BATCH_ROWS} rows per upload")
    good, idx, results = [], [], [None] * len(rows)
    for i, r in enumerate(rows):
        try:
            good.append(validate_features({"features": r}))
            idx.append(i)
        except InputError as e:
            results[i] = {"index": i, "ok": False, "error": str(e)}
    for i, res in zip(idx, engine.predictor.predict_many(good) if good else []):
        results[i] = {"index": i, "ok": True, "predicted_class": res["predicted_class"],
                      "p_malignant": res["probabilities"]["malignant"], "conformal_set": res["conformal"]["prediction_set"],
                      "flags": res["uncertainty"]["reasons"]}
    return {"n": len(rows), "n_ok": len(good), "threshold": engine.predictor.metadata["decision_threshold"],
            "model_version": engine.predictor.version, "results": results}


def make_handler(engine: Engine):
    class H(BaseHTTPRequestHandler):
        server_version = "CellSight"
        timeout = 30  # drop stalled clients instead of holding a thread forever

        def log_message(self, *a):  # quiet
            pass

        def _send(self, code, payload, ctype="application/json"):
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype + ("; charset=utf-8" if "text" in ctype or "json" in ctype else ""))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)

        def _need_model(self) -> bool:
            if engine.predictor is None:
                self._send(503, {"error": "model_not_ready", "detail": engine.message, "state": engine.state})
                return False
            return True

        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path in ("/", "/index.html"):
                    return self._send(200, (ROOT / "web" / "index.html").read_bytes(), "text/html")
                if path == "/api/status":
                    return self._send(200, engine.status())
                if path == "/api/version":
                    return self._send(200, engine.version())
                if path.startswith("/api/") and not engine.authorised(self.headers):
                    return self._send(401, {"error": "unauthorized", "detail": "This server requires an API key (X-API-Key)."})
                if path == "/api/research":
                    data = engine.research()
                    return self._send(200, data or {"available": False, "detail": "No research run found. Run: python -m research.run_all"})
                if path.startswith("/api/") and not self._need_model():
                    return
                routes = {"/api/info": engine.info if engine.predictor else None,
                          "/api/metrics": lambda: engine.predictor.evaluation,
                          "/api/insights": lambda: engine.read_json("insights.json"),
                          "/api/examples": lambda: engine.read_json("examples.json"),
                          "/api/distributions": engine.distributions}
                if path in routes:
                    data = routes[path]()
                    return self._send(200, data if data is not None else {"available": False})
                return self._send(404, {"error": "not_found"})
            except Exception:
                traceback.print_exc()
                return self._send(500, {"error": "internal_error"})

        def do_POST(self):
            path = self.path.split("?")[0]
            try:
                if path not in ("/api/predict", "/api/explain", "/api/curve", "/api/batch"):
                    return self._send(404, {"error": "not_found"})
                if not engine.authorised(self.headers):
                    return self._send(401, {"error": "unauthorized", "detail": "This server requires an API key (X-API-Key)."})
                client = self.client_address[0]
                if os.getenv("CELLSIGHT_TRUST_PROXY", "").lower() in ("1", "true", "yes"):
                    # last hop = the address our own proxy saw; earlier entries can be forged by the client
                    client = (self.headers.get("X-Forwarded-For") or client).split(",")[-1].strip()
                wait = engine.allow(client)
                if wait is not None:
                    self.send_response(429); body = json.dumps({"error": "rate_limited", "retry_after_seconds": wait}).encode()
                    self.send_header("Retry-After", str(wait)); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body)))
                    self.end_headers(); self.wfile.write(body); return
                if not self._need_model():
                    return
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = -1
                if n < 0:  # read(-1) would block until the client disconnects
                    return self._send(400, {"error": "bad_content_length"})
                if n > (MAX_BATCH_BODY if path == "/api/batch" else MAX_BODY):
                    return self._send(413, {"error": "payload_too_large"})
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")  # NaN/Infinity tokens parse; rejected by validation
                except (ValueError, UnicodeDecodeError):
                    return self._send(422, {"error": "invalid_input", "detail": "Malformed JSON"})
                if path == "/api/batch":
                    return self._send(200, run_batch(engine, body))
                vals = validate_features(body)
                if path == "/api/curve":
                    return self._send(200, engine.predictor.curve(vals, str(body.get("feature", ""))))
                return self._send(200, engine.predictor.predict(vals, explain=(path == "/api/explain")))
            except InputError as e:
                return self._send(422, {"error": "invalid_input", "detail": str(e), "note": "Invalid values are never replaced with defaults."})
            except Exception:
                traceback.print_exc()
                return self._send(500, {"error": "internal_error"})

    return H


def serve(engine: Engine, host="127.0.0.1", port=8000) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(engine))
    srv.daemon_threads = True
    return srv
