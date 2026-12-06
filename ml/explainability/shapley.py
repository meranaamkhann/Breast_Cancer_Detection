"""Model-agnostic Monte-Carlo Shapley values (the quantity SHAP estimates), implemented directly so the
app needs no extra dependency. Explains the calibrated malignant-probability of the SAVED model.

For a few background rows b and random feature orderings, features are switched from the background value to
the input's value one at a time; each feature's phi is its average marginal change in model output.
Antithetic (reversed) orderings reduce variance. By construction  sum(phi) == f(x) - mean_b f(b)  (exact additivity).
Values describe the MODEL's behaviour, not medical causation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.features import FEATURES


def shapley_values(model, x: np.ndarray, background: pd.DataFrame, n_perm: int = 16, n_bg: int = 8, seed: int = 0):
    x = np.asarray(x, float)
    d = len(x)
    rng = np.random.default_rng(seed)
    bg = background[FEATURES].to_numpy(float)
    bg = bg[rng.choice(len(bg), size=min(n_bg, len(bg)), replace=False)]
    perms = []
    for _ in range(n_perm):
        p = rng.permutation(d)
        perms += [p, p[::-1]]
    rows, index = [], []  # index entries: (perm_id, bg_id, step)
    for pi, p in enumerate(perms):
        for bi, b in enumerate(bg):
            cur = b.copy()
            rows.append(cur.copy())
            for s, j in enumerate(p):
                cur[j] = x[j]
                rows.append(cur.copy())
    out = model.predict_proba(pd.DataFrame(np.array(rows), columns=FEATURES))[:, 1].reshape(len(perms), len(bg), d + 1)
    phi = np.zeros(d)
    for pi, p in enumerate(perms):
        delta = np.diff(out[pi], axis=1)  # (n_bg, d): marginal effect of the s-th switched feature
        phi[p] += delta.mean(axis=0)
    phi /= len(perms)
    base = float(out[:, :, 0].mean())
    fx = float(out[:, :, -1].mean())
    return phi, base, fx


def top_contributions(phi: np.ndarray, x: np.ndarray, k: int = 10) -> list[dict]:
    order = np.argsort(-np.abs(phi))[:k]
    return [{"feature": FEATURES[i], "value": float(x[i]), "shap": float(phi[i]),
             "direction": "toward_malignant" if phi[i] > 0 else "toward_benign"} for i in order]
