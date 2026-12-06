"""Class-conditional (Mondrian) split-conformal prediction for the binary task.

Nonconformity score of class k for an input with malignant-probability p:
    malignant: 1 - p        benign: p
For each true class k we take the ceil((n_k+1)(1-alpha))-th smallest calibration score as the
cut-off q_k; a new input's prediction set contains every class whose score <= q_k.

Guarantee (under exchangeability of calibration and future data): P(true class in set | class=k) >= 1-alpha,
for each class k. Here the calibration scores are OUT-OF-FOLD predictions on the training set, which is a
cross-conformal-style approximation: coverage is expected to be close to, but is not rigorously guaranteed
at, 1-alpha. The guarantee does NOT cover distribution shift (new scanners/populations) - which is exactly
what external validation must test. Empirical coverage on the held-out test set is reported."""
from __future__ import annotations

import math

import numpy as np

LABELS = {0: "benign", 1: "malignant"}


def fit_conformal(y, p_malignant, alpha: float = 0.1) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p_malignant, float)
    out = {"alpha": alpha, "method": "class-conditional split conformal on out-of-fold scores"}
    for k, name in LABELS.items():
        s = np.sort((1 - p if k == 1 else p)[y == k])
        n = len(s)
        rank = math.ceil((n + 1) * (1 - alpha))
        out[f"q_{name}"] = float(s[rank - 1]) if rank <= n else None  # None -> always include (too few samples)
        out[f"n_{name}"] = int(n)
    return out


def prediction_set(p_malignant: float, c: dict) -> list[str]:
    s = []
    q0, q1 = c["q_benign"], c["q_malignant"]
    if q0 is None or p_malignant <= q0:
        s.append("benign")
    if q1 is None or (1 - p_malignant) <= q1:
        s.append("malignant")
    return s


def empirical_coverage(y, p_malignant, c: dict) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p_malignant, float)
    sets = [prediction_set(float(x), c) for x in p]
    hit = np.array([LABELS[int(t)] in s for t, s in zip(y, sets)])
    sizes = np.array([len(s) for s in sets])
    return {
        "alpha": c["alpha"], "target_coverage": 1 - c["alpha"], "coverage": float(hit.mean()),
        "coverage_benign": float(hit[y == 0].mean()), "coverage_malignant": float(hit[y == 1].mean()),
        "frac_singleton": float((sizes == 1).mean()), "frac_both": float((sizes == 2).mean()),
        "frac_empty": float((sizes == 0).mean()), "n": int(len(y)),
    }
