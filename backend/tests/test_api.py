import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml.features import FEATURES


def _make_client(artifacts, tmp_path, monkeypatch, **env):
    monkeypatch.setenv("ARTIFACT_DIR", str(artifacts))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 't.db'}")
    monkeypatch.setenv("STORE_PREDICTIONS", "true")
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "1000")
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    from backend.app.main import create_app

    return TestClient(create_app())


@pytest.fixture()
def client(artifacts, tmp_path, monkeypatch):
    with _make_client(artifacts, tmp_path, monkeypatch) as c:
        yield c


@pytest.fixture()
def row(dataset_csv):
    return pd.read_csv(dataset_csv).iloc[0][FEATURES].astype(float).to_dict()


def test_health_and_info(client):
    h = client.get("/api/v1/health").json()
    assert h["status"] == "ok" and h["model_loaded"]
    info = client.get("/api/v1/model/info").json()
    assert len(info["supported_features"]) == 30 and info["limitations"]
    fr = info["feature_ranges"]
    assert len(fr) == 30 and all(v["min"] <= v["mean"] <= v["max"] for v in fr.values())


def test_metrics_match_saved_report(client, artifacts):
    assert client.get("/api/v1/model/metrics").json() == json.loads((artifacts / "evaluation.json").read_text())


def test_predict_ok_history_and_conformal(client, row):
    r = client.post("/api/v1/predict", json=row)
    assert r.status_code == 200
    b = r.json()
    assert b["predicted_class"] in {"benign", "malignant"} and "not been validated for clinical use" in b["disclaimer"]
    assert abs(sum(b["probabilities"].values()) - 1) < 1e-9
    assert set(b["conformal"]["prediction_set"]) <= {"benign", "malignant"}
    e = client.get(f"/api/v1/explanations/{b['prediction_id']}")
    assert e.status_code == 200
    assert client.get("/api/v1/explanations/does-not-exist").status_code == 404
    assert client.get("/api/v1/predictions").json()["items"]


def test_explain_can_be_disabled(client, row):
    assert client.post("/api/v1/predict?explain=false", json=row).json()["explanation"] is None


def test_missing_feature_rejected(client, row):
    row.pop("area_mean")
    r = client.post("/api/v1/predict", json=row)
    assert r.status_code == 422 and r.json()["error"] == "invalid_input"


@pytest.mark.parametrize("bad", ["abc", "12.5", None, -1.0])
def test_bad_values_rejected(client, row, bad):
    row["radius_mean"] = bad
    assert client.post("/api/v1/predict", json=row).status_code == 422


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_rejected(client, row, token):
    parts = [f'"{k}": {v}' for k, v in row.items() if k != "radius_mean"] + [f'"radius_mean": {token}']
    body = "{" + ",".join(parts) + "}"
    r = client.post("/api/v1/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_unknown_field_rejected(client, row):
    row["patient_name"] = "x"
    assert client.post("/api/v1/predict", json=row).status_code == 422


def test_malformed_json_rejected(client):
    assert client.post("/api/v1/predict", content="{not json", headers={"Content-Type": "application/json"}).status_code == 422


def test_security_headers_and_request_id(client):
    r = client.get("/api/v1/health")
    assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["X-Request-ID"]


def test_prometheus_metrics(client, row):
    client.post("/api/v1/predict?explain=false", json=row)
    text = client.get("/metrics").text
    assert "onco_http_requests_total" in text and "onco_predictions_total" in text


def test_external_validation_absent_is_404(client):
    assert client.get("/api/v1/model/external-validation").status_code == 404


def test_api_key_enforced_when_configured(artifacts, tmp_path, monkeypatch, row):
    with _make_client(artifacts, tmp_path, monkeypatch, API_KEY="s3cret") as c:
        assert c.post("/api/v1/predict?explain=false", json=row).status_code == 401
        assert c.post("/api/v1/predict?explain=false", json=row, headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.post("/api/v1/predict?explain=false", json=row, headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/api/v1/health").status_code == 200  # health stays open for orchestrators


def test_rate_limit(artifacts, tmp_path, monkeypatch, row):
    with _make_client(artifacts, tmp_path, monkeypatch, RATE_LIMIT_PER_MIN=2) as c:
        codes = [c.post("/api/v1/predict?explain=false", json=row).status_code for _ in range(4)]
        assert codes[:2] == [200, 200] and 429 in codes[2:]


def test_history_disabled_by_default(artifacts, tmp_path, monkeypatch, row):
    with _make_client(artifacts, tmp_path, monkeypatch, STORE_PREDICTIONS="false") as c:
        assert c.post("/api/v1/predict?explain=false", json=row).json()["prediction_id"] is None
        assert c.get("/api/v1/explanations/x").status_code == 404
        assert c.get("/api/v1/predictions").json() == {"enabled": False, "items": []}


def test_alembic_migration_creates_schema(tmp_path, monkeypatch):
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, inspect

    url = f"sqlite:///{tmp_path / 'm.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    command.upgrade(Config("alembic.ini"), "head")
    tables = set(inspect(create_engine(url)).get_table_names())
    assert {"predictions", "audit_events"} <= tables
    assert not {c["name"] for c in inspect(create_engine(url)).get_columns("predictions")} & {"name", "address", "phone"}


def test_database_stores_no_identifier_columns():
    from backend.app.database.db import Prediction

    assert {c.name for c in Prediction.__table__.columns} == {
        "id", "created_at", "model_version", "inputs", "predicted_class", "probability_malignant",
        "decision_threshold", "ood_suspect", "explanation"}


def test_db_url_normalisation():
    from backend.app.core.dburl import normalize_db_url

    assert normalize_db_url("postgres://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert normalize_db_url("postgresql://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert normalize_db_url("sqlite:///x.db") == "sqlite:///x.db"


def test_api_stays_up_and_explains_when_artifacts_are_missing(tmp_path, monkeypatch, row):
    empty = tmp_path / "no_artifacts"; empty.mkdir()
    with _make_client(empty, tmp_path, monkeypatch) as c:
        h = c.get("/api/v1/health")
        assert h.status_code == 503 and h.json()["model_loaded"] is False
        for r in (c.post("/api/v1/predict", json=row), c.get("/api/v1/model/info"), c.get("/api/v1/model/metrics")):
            assert r.status_code == 503 and "make pipeline" in r.json()["detail"]
        assert c.get("/api/v1/predictions").status_code == 200  # independent of the model
