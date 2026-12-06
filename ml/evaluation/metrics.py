"""Metric helpers: threshold metrics, ECE, stratified bootstrap CIs."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score)


def _safe(a, b):
    return float(a / b) if b else None


def threshold_metrics(y, p, thr: float) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens, spec = _safe(tp, tp + fn), _safe(tn, tn + fp)
    prec = _safe(tp, tp + fp)
    f1 = _safe(2 * tp, 2 * tp + fp + fn)
    return {
        "threshold": float(thr), "accuracy": _safe(tp + tn, len(y)), "precision": prec,
        "sensitivity": sens, "recall": sens, "specificity": spec, "f1": f1,
        "false_negative_rate": _safe(fn, tp + fn),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """ECE with equal-width bins on the malignant-class probability:
    sum_b (n_b/N) * |mean(y in b) - mean(p in b)|. Empty bins are skipped."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def probabilistic_metrics(y, p) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }


def bootstrap_ci(y, p, thr: float, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CIs, resampling within each class (stratified).
    These quantify sampling variability of ONE held-out set, not external validity."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    idx1, idx0 = np.where(y == 1)[0], np.where(y == 0)[0]
    draws: dict[str, list] = {}
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(idx1, len(idx1)), rng.choice(idx0, len(idx0))])
        m = {**threshold_metrics(y[i], p[i], thr), **probabilistic_metrics(y[i], p[i])}
        for k in ("accuracy", "precision", "sensitivity", "specificity", "f1",
                  "roc_auc", "pr_auc", "brier"):
            if m[k] is not None:
                draws.setdefault(k, []).append(m[k])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: [float(np.percentile(v, lo)), float(np.percentile(v, hi))] for k, v in draws.items()}
