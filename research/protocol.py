"""Pre-declared experimental protocol. It is written to disk and hashed BEFORE any result is computed,
and every result file carries the hash, so choices cannot be quietly changed after seeing outcomes."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Protocol:
    seed: int = 42
    n_repeats: int = 3            # repeats of stratified k-fold (different shuffles)
    n_outer: int = 5              # outer folds (performance estimation)
    n_inner: int = 3              # inner folds (hyper-parameter search)
    target_sensitivity: float = 0.98   # threshold policy, chosen on each training fold only
    fast_models: bool = False     # True: logistic regression, RBF-SVM, random forest only
    n_boot: int = 2000            # bootstrap resamples for intervals
    n_perm: int = 500             # label permutations for the null-performance test
    noise_levels: tuple = (0.0, 0.05, 0.10, 0.20)   # multiplicative Gaussian measurement noise (relative sd)
    learning_fracs: tuple = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
    leak_repeats: int = 10
    alpha: float = 0.05
    primary_rule: str = "highest mean calibrated ROC-AUC across all outer folds (ties: higher sensitivity)"

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


QUICK = Protocol(n_repeats=1, n_outer=3, fast_models=True, n_boot=100, n_perm=20, noise_levels=(0.0, 0.10),
                 learning_fracs=(0.3, 0.6, 1.0), leak_repeats=3)
