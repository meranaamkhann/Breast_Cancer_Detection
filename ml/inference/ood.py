"""Heuristic out-of-distribution checks. These are descriptive flags computed from the
TRAINING data only; they are NOT a statistical guarantee of reliability."""
from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

RANGE_MARGIN = 0.10  # allowed excursion beyond training min/max, as a fraction of the range
D2_QUANTILE = 0.99


def fit_ood_stats(X_train) -> dict:
    X = np.asarray(X_train, float)
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    lw = LedoitWolf().fit(Z)
    d2 = np.einsum("ij,jk,ik->i", Z, lw.precision_, Z)
    return {
        "min": X.min(0).tolist(), "max": X.max(0).tolist(),
        "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
        "precision": lw.precision_.tolist(), "d2_threshold": float(np.quantile(d2, D2_QUANTILE)),
        "d2_quantile": D2_QUANTILE, "range_margin": RANGE_MARGIN,
    }


def check_ood(x, stats: dict, names: list[str]) -> dict:
    x = np.asarray(x, float)
    lo, hi = np.array(stats["min"]), np.array(stats["max"])
    pad = (hi - lo) * stats["range_margin"]
    outside = [names[i] for i in np.where((x < lo - pad) | (x > hi + pad))[0]]
    z = (x - np.array(stats["mean"])) / np.array(stats["scale"])
    d2 = float(z @ np.array(stats["precision"]) @ z)
    unusual = d2 > stats["d2_threshold"]
    return {"features_outside_training_range": outside, "mahalanobis_d2": d2,
            "unusual_feature_combination": bool(unusual), "is_ood_suspect": bool(outside or unusual)}
