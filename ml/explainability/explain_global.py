"""Global SHAP + feature importance on the HELD-OUT test set, using the saved model.
    python -m ml.explainability.explain_global
Writes artifacts/global_shap.json and artifacts/figures/shap_summary.png."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml.data.loader import load_processed, split_data  # noqa: E402
from ml.explainability.shap_utils import build_explainer, explain  # noqa: E402
from ml.features import FEATURES  # noqa: E402


def main(data, art):
    import shap

    art = Path(art)
    model = joblib.load(art / "model.joblib")
    bg = pd.read_csv(art / "background.csv")
    _, X_te, _, _ = split_data(load_processed(data))
    exp = explain(build_explainer(model, bg), X_te, max_evals=500)
    sv, X = exp.values, X_te[FEATURES].to_numpy(float)
    mean_abs = np.abs(sv).mean(0)
    order = np.argsort(-mean_abs)
    # sanity check: SHAP additivity against the real model output
    pred = model.predict_proba(X_te)[:, 1]
    add_err = float(np.abs(exp.base_values + sv.sum(1) - pred).max())
    top = order[:10]
    rng = X.max(0) - X.min(0)
    norm = (X - X.min(0)) / np.where(rng == 0, 1, rng)
    out = {
        "method": "SHAP permutation explainer on calibrated malignant probability",
        "n_samples": int(len(X)), "units": "probability points", "max_additivity_error": add_err,
        "mean_abs": [{"feature": FEATURES[i], "mean_abs_shap": float(mean_abs[i])} for i in order],
        "beeswarm": [{"feature": FEATURES[i], "shap": sv[:, i].tolist(), "feature_norm": norm[:, i].tolist()}
                     for i in top],
    }
    (art / "global_shap.json").write_text(json.dumps(out))
    shap.summary_plot(sv, X_te[FEATURES], show=False, max_display=15)
    plt.tight_layout(); plt.savefig(art / "figures" / "shap_summary.png", dpi=130); plt.close()
    print(f"[shap] done; max additivity error={add_err:.2e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/wdbc.csv")
    ap.add_argument("--artifacts", default="artifacts")
    a = ap.parse_args()
    main(a.data, a.artifacts)
