from pydantic import BaseModel, ConfigDict, Field, create_model

from ml.features import FEATURES

# One strict, finite, non-negative float field per feature; unknown fields are rejected.
# strict=True rejects numeric strings; allow_inf_nan=False rejects NaN/Infinity.
_fields = {f: (float, Field(..., ge=0, strict=True, allow_inf_nan=False)) for f in FEATURES}

PredictRequest = create_model(
    "PredictRequest", __config__=ConfigDict(extra="forbid"), **_fields
)
PredictRequest.__doc__ = "The 30 WDBC tumour measurements (all required, finite, >= 0)."


class Probabilities(BaseModel):
    benign: float
    malignant: float


class PredictResponse(BaseModel):
    prediction_id: str | None = None
    model_version: str
    predicted_class: str
    decision_threshold: float
    probabilities: Probabilities
    probability_note: str
    conformal: dict
    uncertainty: dict
    input_diagnostics: dict
    explanation: dict | None
    disclaimer: str
