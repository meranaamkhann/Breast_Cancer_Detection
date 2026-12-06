"""Model loading + prediction. The model is loaded from disk, never retrained at startup."""
from __future__ import annotations

import json
import threading
from collections import OrderedDict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.calibration.conformal import prediction_set
from ml.features import DISCLAIMER, FEATURES
from ml.inference.ood import check_ood


class ArtifactError(RuntimeError):
    pass


class InputError(ValueError):
    """Raised for invalid caller input (maps to HTTP 422)."""


class Predictor:
    def __init__(self, artifact_dir: str | Path):
        d = Path(artifact_dir)
        for f in ("model.joblib", "metadata.json", "evaluation.json", "background.csv"):
            if not (d / f).exists():
                raise ArtifactError(f"Missing artifact {d / f}. Run `make pipeline` first.")
        self.dir = d
        self.model = joblib.load(d / "model.joblib")
        self.metadata = json.loads((d / "metadata.json").read_text())
        self.evaluation = json.loads((d / "evaluation.json").read_text())
        if self.metadata["feature_order"] != FEATURES:
            raise ArtifactError("Feature order in artifact does not match code; retrain.")
        self.background = pd.read_csv(d / "background.csv")
        self._explainer = None
        self._lock = threading.Lock()
        self._cache: OrderedDict = OrderedDict()

    @property
    def version(self) -> str:
        return self.metadata["model_version"]

    def _frame(self, values: dict) -> pd.DataFrame:
        missing = [f for f in FEATURES if f not in values]
        if missing:
            raise InputError(f"Missing features: {missing}")
        x = np.array([values[f] for f in FEATURES], float)
        if not np.isfinite(x).all():
            raise InputError("Non-finite value in input")
        return pd.DataFrame([x], columns=FEATURES)  # enforced training column order

    def predict(self, values: dict, explain: bool = True) -> dict:
        X = self._frame(values)
        p = float(self.model.predict_proba(X)[0, 1])
        thr = float(self.metadata["decision_threshold"])
        ood = check_ood(X.iloc[0].to_numpy(), self.metadata["ood_stats"], FEATURES)
        lo, hi = self.metadata["uncertain_band"]
        reasons = []
        if lo < p < hi:
            reasons.append(f"Model probability is in the indeterminate band ({lo}-{hi}).")
        if ood["features_outside_training_range"]:
            reasons.append("Some inputs lie outside the range observed in the training data: "
                           + ", ".join(ood["features_outside_training_range"]))
        if ood["unusual_feature_combination"]:
            reasons.append("The combination of feature values is unusual relative to the training data.")
        pset = prediction_set(p, self.metadata["conformal"])
        c = self.metadata["conformal"]
        if len(pset) == 2:
            reasons.append("Conformal prediction set contains both classes: the model cannot separate them "
                           f"at the {1 - c['alpha']:.0%} level.")
        elif len(pset) == 0:
            reasons.append("Conformal prediction set is empty: the input is atypical for both classes.")
        result = {
            "conformal": {"alpha": c["alpha"], "prediction_set": pset, "target_class_coverage": 1 - c["alpha"],
                          "note": "Class-conditional conformal set; valid only under exchangeability with the "
                                  "training data and approximate here (out-of-fold scores). No guarantee under distribution shift."},
            "model_version": self.version,
            "predicted_class": "malignant" if p >= thr else "benign",
            "decision_threshold": thr,
            "probabilities": {"benign": 1 - p, "malignant": p},
            "probability_note": ("Model-estimated, calibrated on a small historical dataset. "
                                 "It is not a probability of disease for an individual."),
            "uncertainty": {"level": "elevated" if reasons else "no_flags", "reasons": reasons,
                            "basis": "Conformal prediction set (approximate coverage, see 'conformal') plus heuristic flags "
                                     "(probability band, training-range, Mahalanobis). Not a clinical confidence interval."},
            "input_diagnostics": ood,
            "explanation": None,
            "disclaimer": DISCLAIMER,
        }
        if explain:
            result["explanation"] = self._explain(X)
        return result

    def _explain(self, X: pd.DataFrame):
        key = tuple(X.iloc[0].to_numpy().tolist())
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        try:
            from ml.explainability.shap_utils import build_explainer, explain, top_contributions

            with self._lock:  # explainers are not guaranteed thread-safe; also bounds CPU use
                if self._explainer is None:
                    self._explainer = build_explainer(self.model, self.background)
                e = explain(self._explainer, X, max_evals=300)
            vals = e.values[0]
            top = top_contributions(vals, X.iloc[0].to_numpy())
            shown = sum(c["shap"] for c in top)
            out = {"method": "SHAP (permutation explainer)", "units": "malignant-probability points",
                   "base_value": float(e.base_values[0]), "contributions": top,
                   "other_features_sum": float(vals.sum() - shown), "n_other_features": len(vals) - len(top),
                   "caveat": "Describes the model's behaviour, not medical causation."}
            self._cache[key] = out
            if len(self._cache) > 256:
                self._cache.popitem(last=False)
            return out
        except ImportError:
            return {"unavailable": "shap is not installed"}
