"""SHAP explanations computed against the actual saved model (including calibration).

The explained quantity is the model's calibrated malignant-class probability, so SHAP
values are additive contributions in probability units relative to the background mean.
A model-agnostic permutation explainer is used because the final model may be a
calibrated ensemble of pipelines, which tree-/linear-specific explainers cannot wrap.
Contributions describe the MODEL's behaviour; they are not medical causation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.features import FEATURES


def build_explainer(model, background: pd.DataFrame, seed: int = 42):
    import shap  # lazy import: heavy optional-at-test-time dependency

    def f(a):
        return model.predict_proba(pd.DataFrame(a, columns=FEATURES))[:, 1]

    masker = shap.maskers.Independent(background[FEATURES].to_numpy(float), max_samples=100)
    return shap.Explainer(f, masker, algorithm="permutation", seed=seed, feature_names=FEATURES)


def explain(explainer, X: pd.DataFrame, max_evals: int = 500):
    return explainer(X[FEATURES].to_numpy(float), max_evals=max_evals)


def top_contributions(values: np.ndarray, x: np.ndarray, k: int = 10) -> list[dict]:
    order = np.argsort(-np.abs(values))[:k]
    return [{"feature": FEATURES[i], "value": float(x[i]), "shap": float(values[i]),
             "direction": "toward_malignant" if values[i] > 0 else "toward_benign"} for i in order]
