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
                raise ArtifactError(f"Missing artifact {d / f}. Run `python run.py` to train it.")
        self.dir = d
        self.metadata = json.loads((d / "metadata.json").read_text())
        expected = self.metadata.get("model_sha256")
        if expected:  # joblib files are pickles: refuse to load a file that differs from what training produced
            from ml.data.loader import file_sha256

            if file_sha256(d / "model.joblib") != expected:
                raise ArtifactError("model.joblib does not match the checksum recorded at training time (tampered or stale). "
                                    "Run `python run.py --retrain`.")
        self.model = joblib.load(d / "model.joblib")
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
        result = self._assemble(X.iloc[0].to_numpy(), p)
        if explain:
            result["explanation"] = self._explain(X)
        return result

    def predict_many(self, rows: list[dict]) -> list[dict]:
        """One vectorised model call for many validated rows (batch screen); no explanations."""
        X = pd.DataFrame([[float(r[f]) for f in FEATURES] for r in rows], columns=FEATURES)
        P = self.model.predict_proba(X)[:, 1]
        return [self._assemble(X.iloc[i].to_numpy(), float(P[i])) for i in range(len(rows))]

    def curve(self, values: dict, feature: str, n: int = 41) -> dict:
        """What-if: model output as ONE feature sweeps its range while the others stay fixed."""
        if feature not in FEATURES:
            raise InputError(f"Unknown feature: {feature}")
        base = self._frame(values).iloc[0]
        i = FEATURES.index(feature)
        top = max(self.metadata["ood_stats"]["max"][i], float(base[feature])) * 1.05
        xs = np.linspace(0, top, n)
        X = pd.DataFrame([base.to_numpy()] * n, columns=FEATURES)
        X[feature] = xs
        ps = self.model.predict_proba(X)[:, 1]
        thr = float(self.metadata["decision_threshold"])
        cross = next((float(xs[k]) for k in range(1, n) if (ps[k - 1] >= thr) != (ps[k] >= thr)), None)
        return {"feature": feature, "xs": xs.tolist(), "probs": ps.tolist(), "current": float(base[feature]),
                "threshold": thr, "first_crossing": cross}

    def _assemble(self, x: np.ndarray, p: float) -> dict:
        thr = float(self.metadata["decision_threshold"])
        ood = check_ood(x, self.metadata["ood_stats"], FEATURES)
        lo, hi = self.metadata["uncertain_band"]
        reasons = []
        if lo < p < hi:
            reasons.append(f"The estimate is between {lo:.0%} and {hi:.0%}, where the model is least decisive.")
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
            "probability_note": ("Model estimate from a small historical dataset"
                                 + (" (no extra calibration step selected). " if self.metadata["calibration_method"] == "none"
                                    else " (post-hoc calibrated). ")
                                 + "It is not a probability of disease for an individual."),
            "uncertainty": {"level": "elevated" if reasons else "no_flags", "reasons": reasons,
                            "basis": "Conformal prediction set (approximate coverage, see 'conformal') plus heuristic flags "
                                     "(probability band, training-range, Mahalanobis). Not a clinical confidence interval."},
            "input_diagnostics": ood,
            "explanation": None,
            "disclaimer": DISCLAIMER,
        }
        return result

    def _explain(self, X: pd.DataFrame):
        key = tuple(X.iloc[0].to_numpy().tolist())
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        from ml.explainability.shapley import shapley_values, top_contributions

        with self._lock:  # bounds CPU use under concurrent requests
            phi, base, fx = shapley_values(self.model, X.iloc[0].to_numpy(), self.background)
        top = top_contributions(phi, X.iloc[0].to_numpy())
        out = {"method": "Monte-Carlo Shapley values (SHAP-style, model-agnostic)", "units": "malignant-probability points",
               "base_value": base, "output_value": fx, "contributions": top,
               "other_features_sum": float(phi.sum() - sum(c["shap"] for c in top)), "n_other_features": len(phi) - len(top),
               "caveat": "Describes the model's behaviour, not medical causation."}
        with self._lock:
            self._cache[key] = out
            if len(self._cache) > 256:
                self._cache.popitem(last=False)
        return out
