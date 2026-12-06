import json
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from backend.app.core import metrics
from backend.app.core.security import require_api_key
from backend.app.database.db import AuditEvent, Prediction
from backend.app.schemas.predict import PredictRequest, PredictResponse
from ml.features import BASE_FEATURES, DESCRIPTIONS, DISCLAIMER, FEATURES, STAT_DESCRIPTIONS, STATS

log = logging.getLogger("onco.api")
router = APIRouter(prefix="/api/v1")

LIMITATIONS = [
    "Research/educational prototype; not clinically validated; not a medical device.",
    "Trained on one small (569-sample) historical dataset; no independent external validation.",
    "A 'benign' output does not rule out cancer; a 'malignant' output does not confirm it.",
    "Probabilities are model estimates and may not transfer to other populations or imaging pipelines.",
]


def _state(request: Request):
    return request.app.state


def _pred(request: Request):
    """The loaded predictor, or an actionable 503 when artifacts are missing."""
    p = request.app.state.predictor
    if p is None:
        raise HTTPException(503, detail=(request.app.state.startup_error or "Model not loaded") +
                            " Generate them with: python -m ml.data.acquire && python -m ml.training.train "
                            "&& python -m ml.explainability.explain_global (or `make pipeline`), then restart the API.")
    return p


@router.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_api_key)])
def predict(body: PredictRequest, request: Request, explain: bool = True):  # type: ignore[valid-type]
    """`explain=false` skips SHAP (faster); the explanation is cached per identical input otherwise."""
    st = _state(request)
    result = _pred(request).predict(body.model_dump(), explain=explain)
    metrics.observe_prediction(result["predicted_class"])
    pid = None
    if st.settings.store_predictions:
        with st.session_factory() as s:
            rec = Prediction(model_version=result["model_version"], inputs=body.model_dump(),
                             predicted_class=result["predicted_class"],
                             probability_malignant=result["probabilities"]["malignant"],
                             decision_threshold=result["decision_threshold"],
                             ood_suspect=result["input_diagnostics"]["is_ood_suspect"],
                             explanation=result["explanation"])
            s.add(rec)
            s.add(AuditEvent(event="prediction_stored", detail={"model_version": result["model_version"]}))
            s.commit()
            pid = rec.id
    log.info("prediction", extra={"extra_fields": {"class": result["predicted_class"], "stored": bool(pid)}})
    return {**result, "prediction_id": pid}


@router.get("/health")
def health(request: Request):
    st = _state(request)
    db_ok = True
    try:
        with st.session_factory() as s:
            s.execute(text("SELECT 1"))
    except Exception:  # noqa: BLE001
        db_ok = False
    if st.predictor is None:
        return JSONResponse(status_code=503, content={"status": "unavailable", "model_loaded": False,
                                                      "detail": st.startup_error, "database": "ok" if db_ok else "unreachable"})
    return {"status": "ok" if db_ok else "degraded", "model_loaded": True,
            "model_version": st.predictor.version, "database": "ok" if db_ok else "unreachable",
            "prediction_history_enabled": st.settings.store_predictions}


@router.get("/model/info")
def model_info(request: Request):
    m = _pred(request).metadata
    o = m["ood_stats"]  # computed from TRAINING data only
    ranges = {f: {"min": o["min"][i], "max": o["max"][i], "mean": o["mean"][i]} for i, f in enumerate(FEATURES)}
    return {
        "feature_ranges": ranges,
        "model_name": m["selected_model"], "calibration_method": m["calibration_method"],
        "model_version": m["model_version"], "decision_threshold": m["decision_threshold"],
        "threshold_policy": m["threshold_policy"], "trained_at": m["trained_at"],
        "training_dataset": {"name": "Wisconsin Diagnostic Breast Cancer (WDBC)",
                             "provenance": m["dataset_provenance"], "sha256": m["training_data_sha256"],
                             "n_train": m["n_train"]},
        "supported_features": [
            {"name": f"{b}_{st}", "base": b, "statistic": st, "description": DESCRIPTIONS[b]}
            for st in STATS for b in BASE_FEATURES],
        "feature_statistics": STAT_DESCRIPTIONS, "base_features": BASE_FEATURES,
        "limitations": LIMITATIONS, "library_versions": m["library_versions"], "disclaimer": DISCLAIMER,
    }


@router.get("/model/metrics")
def model_metrics(request: Request):
    """Returns the saved evaluation report exactly as produced by the training pipeline."""
    return _pred(request).evaluation


@router.get("/model/explainability")
def global_explainability(request: Request):
    p = Path(_pred(request).dir) / "global_shap.json"
    if not p.exists():
        raise HTTPException(404, "Global explanations not generated. Run `python -m ml.explainability.explain_global`.")
    ev = _pred(request).evaluation
    return {**json.loads(p.read_text()), "permutation_importance": ev["permutation_importance"]}


@router.get("/explanations/{prediction_id}", dependencies=[Depends(require_api_key)])
def get_explanation(prediction_id: str, request: Request):
    st = _state(request)
    if not st.settings.store_predictions:
        raise HTTPException(404, "Prediction history is disabled.")
    with st.session_factory() as s:
        rec = s.get(Prediction, prediction_id)
    if rec is None:
        raise HTTPException(404, "Prediction not found.")
    return {"prediction_id": rec.id, "model_version": rec.model_version, "explanation": rec.explanation,
            "disclaimer": DISCLAIMER}


@router.get("/predictions", dependencies=[Depends(require_api_key)])
def recent_predictions(request: Request, limit: int = 10):
    st = _state(request)
    if not st.settings.store_predictions:
        return {"enabled": False, "items": []}
    limit = max(1, min(limit, 50))
    with st.session_factory() as s:
        rows = s.query(Prediction).order_by(Prediction.created_at.desc()).limit(limit).all()
    return {"enabled": True, "items": [
        {"id": r.id, "created_at": r.created_at.isoformat(), "model_version": r.model_version,
         "predicted_class": r.predicted_class, "probability_malignant": r.probability_malignant,
         "ood_suspect": r.ood_suspect} for r in rows]}


@router.get("/model/external-validation")
def external_validation(request: Request):
    p = Path(_pred(request).dir) / "external_validation.json"
    if not p.exists():
        raise HTTPException(404, "No external validation has been performed for this model.")
    return json.loads(p.read_text())
