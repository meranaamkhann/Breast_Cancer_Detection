"""Inference for repeated cross-validation (Nadeau & Bengio 2003 correction) and multiple comparisons."""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def nb_interval(values, n_train, n_test, alpha=0.05, bounds=None) -> dict:
    """Mean and corrected CI. Fold results overlap in training data, so the naive SE is too small;
    variance is inflated by (1/J + n_test/n_train)."""
    v = np.asarray(values, float)
    J = len(v)
    mean = float(v.mean())
    if J < 2:
        return {"mean": mean, "sd": 0.0, "lo": mean, "hi": mean, "J": J}
    var = v.var(ddof=1)
    se = np.sqrt((1 / J + n_test / n_train) * var)
    t = sps.t.ppf(1 - alpha / 2, J - 1)
    lo, hi = float(mean - t * se), float(mean + t * se)
    clipped = False
    if bounds is not None:  # a proportion/AUC cannot leave [0, 1]; the interval is truncated and flagged
        clipped = lo < bounds[0] or hi > bounds[1]
        lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
    return {"mean": mean, "sd": float(np.sqrt(var)), "lo": lo, "hi": hi, "J": J, "truncated": clipped}


def nb_ttest(diffs, n_train, n_test) -> dict:
    d = np.asarray(diffs, float)
    J = len(d)
    if J < 2 or np.allclose(d, d[0]) and abs(d[0]) < 1e-15:
        return {"t": 0.0, "p": 1.0}
    var = d.var(ddof=1)
    if var <= 1e-18:
        return {"t": float("inf"), "p": 0.0}
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    return {"t": float(t), "p": float(2 * sps.t.sf(abs(t), J - 1))}


def wilcoxon_p(diffs) -> float:
    d = np.asarray(diffs, float)
    if np.allclose(d, 0):
        return 1.0
    try:
        return float(sps.wilcoxon(d).pvalue)
    except ValueError:
        return 1.0


def holm(pvals) -> list[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
