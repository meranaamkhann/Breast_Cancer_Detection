"""CellSight server: standard library only (+ the ml package). One process serves the UI and the JSON API.
It can start BEFORE a model exists: a background thread downloads the data and trains, and /api/status reports progress."""
from __future__ import annotations

import json
import math
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ml.features import BASE_FEATURES, DESCRIPTIONS, DISCLAIMER, FEATURES
from ml.inference.predictor import ArtifactError, InputError, Predictor

ROOT = Path(__file__).resolve().parent.parent
MAX_BODY = 64 * 1024
LIMITATIONS = [
    "Research/educational demo; not clinically validated; not a medical device.",
    "Trained on one small (569-sample) historical dataset; no independent external validation.",
    "A 'benign' output does not rule out cancer; a 'malignant' output does not confirm it.",
    "Estimates may not transfer to other populations, scanners or imaging pipelines.",
]


class Engine:
    """Owns the loaded model and the (optional) background bootstrap."""

    def __init__(self, artifact_dir="artifacts", data_dir="data", full=False, allow_fallback=True):
        self.artifact_dir, self.data_dir, self.full, self.allow_fallback = Path(artifact_dir), Path(data_dir), full, allow_fallback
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
        elif not math.isfinite(v):
            problems.append(f"{f}: must be finite")
        elif v < 0:
            problems.append(f"{f}: must be >= 0")
    if problems:
        raise InputError("; ".join(problems[:6]) + (f" (+{len(problems) - 6} more)" if len(problems) > 6 else ""))
    return {f: float(feats[f]) for f in FEATURES}


def make_handler(engine: Engine):
    class H(BaseHTTPRequestHandler):
        server_version = "CellSight"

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
                if path.startswith("/api/") and not self._need_model():
                    return
                routes = {"/api/info": engine.info if engine.predictor else None,
                          "/api/metrics": lambda: engine.predictor.evaluation,
                          "/api/insights": lambda: engine.read_json("insights.json"),
                          "/api/examples": lambda: engine.read_json("examples.json")}
                if path in routes:
                    return self._send(200, routes[path]())
                return self._send(404, {"error": "not_found"})
            except Exception:
                traceback.print_exc()
                return self._send(500, {"error": "internal_error"})

        def do_POST(self):
            path = self.path.split("?")[0]
            try:
                if path not in ("/api/predict", "/api/explain"):
                    return self._send(404, {"error": "not_found"})
                if not self._need_model():
                    return
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_BODY:
                    return self._send(413, {"error": "payload_too_large"})
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")  # NaN/Infinity tokens parse; rejected by validation
                except (ValueError, UnicodeDecodeError):
                    return self._send(422, {"error": "invalid_input", "detail": "Malformed JSON"})
                vals = validate_features(body)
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
