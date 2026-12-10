"""Metrics used in clinical prediction-model reporting: calibration slope/intercept, equal-mass ECE,
decision-curve net benefit, DeLong's AUC comparison."""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def _irls(X, y, offset=None, iters=100, ridge=1e-6):
    """Logistic regression by Newton-Raphson (tiny ridge for stability). Returns coefficients."""
    n, k = X.shape
    off = np.zeros(n) if offset is None else offset
    b = np.zeros(k)
    for _ in range(iters):
        eta = np.clip(X @ b + off, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu) + 1e-9
        H = X.T @ (X * W[:, None]) + ridge * np.eye(k)
        step = np.linalg.solve(H, X.T @ (y - mu) - ridge * b)
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


def calibration_slope_intercept(y, p) -> dict:
    """Slope: coefficient of logit(p) in a logistic recalibration model (ideal 1).
    Intercept ('calibration-in-the-large'): intercept with slope fixed at 1 (ideal 0)."""
    y = np.asarray(y, float)
    z = logit(p)
    slope = _irls(np.column_stack([np.ones_like(z), z]), y)[1]
    citl = _irls(np.ones((len(z), 1)), y, offset=z)[0]
    return {"slope": float(slope), "intercept": float(citl)}


def ece_equal_mass(y, p, n_bins=10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p)
    out = 0.0
    for idx in np.array_split(order, n_bins):
        if len(idx):
            out += len(idx) / len(y) * abs(y[idx].mean() - p[idx].mean())
    return float(out)


def net_benefit(y, p, thresholds):
    y, p = np.asarray(y), np.asarray(p)
    n, prev = len(y), y.mean()
    nb_model, nb_all = [], []
    for t in thresholds:
        pred = p >= t
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        w = t / (1 - t)
        nb_model.append(tp / n - fp / n * w)
        nb_all.append(prev - (1 - prev) * w)
    return np.array(nb_model), np.array(nb_all)


# ---- DeLong (Sun & Xu 2014 fast implementation) ----
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N)
    out[J] = T
    return out


def delong_two_models(y, p1, p2) -> dict:
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")
    m = int(y.sum())
    n = len(y) - m
    preds = np.vstack([np.asarray(p1, float)[order], np.asarray(p2, float)[order]])
    pos, neg = preds[:, :m], preds[:, m:]
    tx = np.array([_midrank(r) for r in pos]); ty = np.array([_midrank(r) for r in neg]); tz = np.array([_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = float(aucs[0] - aucs[1])
    if var <= 1e-18:
        return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": diff, "p": 1.0 if abs(diff) < 1e-12 else 0.0}
    z = diff / np.sqrt(var)
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": diff, "se": float(np.sqrt(var)), "z": float(z),
            "p": float(2 * (1 - sps.norm.cdf(abs(z))))}


def bootstrap_stat(y, p, fn, n_boot=1000, seed=0, alpha=0.05):
    """Stratified percentile bootstrap of fn(y, p) -> scalar or array."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    draws = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        draws.append(fn(y[i], p[i]))
    d = np.array(draws)
    return np.percentile(d, 100 * alpha / 2, axis=0), np.percentile(d, 100 * (1 - alpha / 2), axis=0)
