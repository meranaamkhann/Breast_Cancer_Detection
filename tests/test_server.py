import json
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager

import pandas as pd

from app.server import Engine, serve
from ml.features import FEATURES


@contextmanager
def running(artifacts):
    eng = Engine(artifact_dir=artifacts, data_dir=artifacts / "_d")
    assert eng.try_load() or True
    srv = serve(eng, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", eng
    finally:
        srv.shutdown()


def call(url, body=None, raw=None, ctype="application/json"):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, headers={"Content-Type": ctype} if data is not None else {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read()) if "json" in r.headers.get("Content-Type", "") else r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), e.headers


def row(dataset_csv):
    return pd.read_csv(dataset_csv).iloc[0][FEATURES].astype(float).to_dict()


def test_pages_and_status(artifacts):
    with running(artifacts) as (u, _):
        s, b, h = call(u + "/")
        assert s == 200 and b"CellSight" in b and h["X-Content-Type-Options"] == "nosniff"
        s, st, _ = call(u + "/api/status")
        assert s == 200 and st["ready"] is True and st["state"] == "ready"
        assert call(u + "/api/nope")[0] == 404


def test_info_metrics_examples_insights(artifacts):
    with running(artifacts) as (u, _):
        info = call(u + "/api/info")[1]
        fr = info["feature_ranges"]
        assert len(fr) == 30 and all(v["min"] <= v["mean"] <= v["max"] for v in fr.values())
        assert info["external_validation"] is None and "not been validated" in info["disclaimer"]
        ev = call(u + "/api/metrics")[1]
        assert ev["selected_model"] == info["model_name"] and ev["mode"] in ("quick", "full")
        ex = call(u + "/api/examples")[1]
        assert len(ex) == 6 and {e["label"] for e in ex} == {"benign", "malignant"} and len(ex[0]["values"]) == 30
        assert len(call(u + "/api/insights")[1]["class_separation"]) == 10


def test_predict_and_explain_are_consistent(artifacts, dataset_csv):
    with running(artifacts) as (u, _):
        v = row(dataset_csv)
        s, r, _ = call(u + "/api/predict", {"features": v})
        assert s == 200 and r["explanation"] is None
        assert abs(r["probabilities"]["benign"] + r["probabilities"]["malignant"] - 1) < 1e-9
        assert set(r["conformal"]["prediction_set"]) <= {"benign", "malignant"} and "not been validated" in r["disclaimer"]
        s, e, _ = call(u + "/api/explain", {"features": v})
        ex = e["explanation"]
        assert abs(ex["output_value"] - e["probabilities"]["malignant"]) < 1e-9  # explains the real model output
        total = ex["base_value"] + sum(c["shap"] for c in ex["contributions"]) + ex["other_features_sum"]
        assert abs(total - ex["output_value"]) < 1e-9  # exact additivity
        assert call(u + "/api/explain", {"features": v})[1]["explanation"] == ex  # deterministic/cached


def test_strict_input_validation(artifacts, dataset_csv):
    with running(artifacts) as (u, _):
        good = row(dataset_csv)
        bad_cases = []
        m = dict(good); m.pop("area_mean"); bad_cases.append({"features": m})
        for v in ("abc", None, True, -1.0, [1]):
            x = dict(good); x["radius_mean"] = v; bad_cases.append({"features": x})
        x = dict(good); x["patient_name"] = "x"; bad_cases.append({"features": x})
        bad_cases += [{}, {"features": []}, []]
        for b in bad_cases:
            s, r, _ = call(u + "/api/predict", b)
            assert s == 422 and r["error"] == "invalid_input", b
        for token in ("NaN", "Infinity", "-Infinity"):
            parts = [f'"{k}": {val}' for k, val in good.items() if k != "radius_mean"] + [f'"radius_mean": {token}']
            s, r, _ = call(u + "/api/predict", raw=('{"features": {' + ",".join(parts) + "}}").encode())
            assert s == 422, token
        assert call(u + "/api/predict", raw=b"{not json")[0] == 422
        assert call(u + "/api/predict", raw=b"x" * 70000)[0] == 413


def test_model_not_ready_gives_actionable_503(tmp_path):
    eng = Engine(artifact_dir=tmp_path / "none", data_dir=tmp_path / "d")  # not bootstrapped
    srv = serve(eng, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        u = f"http://127.0.0.1:{srv.server_address[1]}"
        assert call(u + "/api/status")[1]["ready"] is False
        s, r, _ = call(u + "/api/info")
        assert s == 503 and r["error"] == "model_not_ready"
        assert call(u + "/api/predict", {"features": {}})[0] == 503
        assert call(u + "/")[0] == 200  # the UI itself always loads and can show progress
    finally:
        srv.shutdown()


def test_curve_batch_and_distributions(artifacts, dataset_csv):
    import shutil
    d = artifacts / "_d" / "processed"; d.mkdir(parents=True, exist_ok=True); shutil.copy(dataset_csv, d / "wdbc.csv")
    with running(artifacts) as (u, _):
        v = row(dataset_csv)
        # what-if curve
        s, c, _ = call(u + "/api/curve", {"features": v, "feature": "radius_worst"})
        assert s == 200 and len(c["xs"]) == len(c["probs"]) == 41 and all(0 <= p <= 1 for p in c["probs"])
        assert c["current"] == v["radius_worst"] and c["xs"][0] == 0
        assert call(u + "/api/curve", {"features": v, "feature": "nope"})[0] == 422
        # batch: good rows scored, bad rows reported (never repaired)
        bad = dict(v); bad["area_mean"] = -5
        short = {"radius_mean": 1}
        s, b, _ = call(u + "/api/batch", {"rows": [v, bad, short, v]})
        assert s == 200 and b["n"] == 4 and b["n_ok"] == 2
        assert [r["ok"] for r in b["results"]] == [True, False, False, True]
        assert b["results"][0]["p_malignant"] == b["results"][3]["p_malignant"]
        single = call(u + "/api/predict", {"features": v})[1]["probabilities"]["malignant"]
        assert abs(b["results"][0]["p_malignant"] - single) < 1e-9  # batch == single path
        assert call(u + "/api/batch", {"rows": []})[0] == 422
        assert call(u + "/api/batch", {"rows": [v] * 501})[0] == 422
        # distributions come from the training split only
        s, dist, _ = call(u + "/api/distributions")
        f = dist["features"]["radius_mean"]
        assert s == 200 and len(f["benign"]) == 24 and abs(sum(f["benign"]) - 1) < 0.01 and f["malignant_median"] > f["benign_median"]


def test_version_research_and_integrity(artifacts, dataset_csv, tmp_path):
    with running(artifacts) as (u, eng):
        s, v, _ = call(u + "/api/version")
        assert s == 200 and v["product"] == "CellSight" and v["model_version"] and v["auth_required"] is False
        s2, none, _ = call(u + "/api/research"); assert s2 == 200 and none["available"] is False   # nothing run yet (not an HTTP error)
        eng.research_dir = tmp_path / "ro"; (eng.research_dir).mkdir()
        (eng.research_dir / "results.json").write_text(json.dumps({"primary": "x"}))
        assert call(u + "/api/research")[1] == {"primary": "x"}
    import shutil
    bad = tmp_path / "tampered"; shutil.copytree(artifacts, bad, ignore=shutil.ignore_patterns("_d"))
    with open(bad / "model.joblib", "ab") as f:
        f.write(b"x")                                                    # any change must be refused
    from ml.inference.predictor import ArtifactError, Predictor
    try:
        Predictor(bad)
        raise AssertionError("tampered model was loaded")
    except ArtifactError as e:
        assert "checksum" in str(e)


def test_api_key_and_rate_limit(artifacts, dataset_csv):
    v = row(dataset_csv)
    eng = Engine(artifact_dir=artifacts, data_dir=artifacts / "_d", api_key="s3cret", rate_limit_per_min=3); eng.try_load()
    srv = serve(eng, "127.0.0.1", 0); threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        u = f"http://127.0.0.1:{srv.server_address[1]}"
        def post(key=None):
            req = urllib.request.Request(u + "/api/predict", data=json.dumps({"features": v}).encode(), headers={"Content-Type": "application/json", **({"X-API-Key": key} if key else {})})
            try:
                with urllib.request.urlopen(req) as r: return r.status
            except urllib.error.HTTPError as e: return e.code
        assert call(u + "/api/status")[0] == 200 and call(u + "/api/version")[0] == 200   # open for health checks
        assert call(u + "/api/info")[0] == 401 and post() == 401 and post("wrong") == 401
        assert [post("s3cret") for _ in range(5)][:3] == [200, 200, 200] and post("s3cret") == 429
    finally:
        srv.shutdown()
