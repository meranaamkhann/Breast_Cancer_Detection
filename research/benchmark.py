"""Repeated nested cross-validation benchmark.

For every outer fold (n_repeats x n_outer) and every candidate model:
  1. tune hyper-parameters by inner CV on the TRAINING fold only (GridSearchCV, ROC-AUC),
  2. fit a Platt-calibrated copy on the training fold,
  3. choose the decision threshold from inner cross-validated predictions on the training fold only
     (policy: highest threshold <= 0.5 with sensitivity >= target),
  4. score the untouched test fold: discrimination, calibration, and classification at 0.5 and at the chosen threshold.
Predictions from repeat 0 are pooled (each sample predicted exactly once) for the pooled analyses."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from ml.evaluation.metrics import expected_calibration_error, threshold_metrics
from ml.training.candidates import make_candidates
from ml.training.train import choose_threshold
from research.metrics_extra import calibration_slope_intercept, ece_equal_mass

CLS_KEYS = ("sensitivity", "specificity", "precision", "f1", "accuracy", "false_negative_rate")


def _py(v):
    return v.item() if hasattr(v, "item") else v


def _disc(y, p):
    return {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "logloss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
            "ece": expected_calibration_error(y, p), "ece_mass": ece_equal_mass(y, p)}


def tuned_fit(est, grid, X, y, n_inner, seed):
    gs = GridSearchCV(clone(est), grid, scoring="roc_auc", cv=StratifiedKFold(n_inner, shuffle=True, random_state=seed + 1000),
                      n_jobs=-1)
    gs.fit(X, y)
    return gs


def run_model(name, est, grid, X, y, proto, progress=lambda m: None):
    folds, oof_cal, oof_raw = [], np.full(len(y), np.nan), np.full(len(y), np.nan)
    n = len(y)
    for rep in range(proto.n_repeats):
        outer = StratifiedKFold(proto.n_outer, shuffle=True, random_state=proto.seed + rep)
        for k, (tr, te) in enumerate(outer.split(X, y)):
            progress(f"{name}: repeat {rep + 1}/{proto.n_repeats}, fold {k + 1}/{proto.n_outer}")
            Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
            gs = tuned_fit(est, grid, Xtr, ytr, proto.n_inner, proto.seed + rep * 100 + k)
            best = gs.best_estimator_
            p_raw = best.predict_proba(Xte)[:, 1]
            cal = CalibratedClassifierCV(clone(best), method="sigmoid", cv=3).fit(Xtr, ytr)
            p_cal = cal.predict_proba(Xte)[:, 1]
            oof_tr = cross_val_predict(CalibratedClassifierCV(clone(best), method="sigmoid", cv=3), Xtr, ytr,
                                       cv=StratifiedKFold(3, shuffle=True, random_state=proto.seed + k), method="predict_proba")[:, 1]
            thr = choose_threshold(ytr.to_numpy(), oof_tr, proto.target_sensitivity)
            at05, atthr = threshold_metrics(yte, p_cal, 0.5), threshold_metrics(yte, p_cal, thr)
            folds.append({"rep": rep, "fold": k, "n_train": len(tr), "n_test": len(te), "threshold": float(thr),
                          "best_params": {a: _py(b) for a, b in gs.best_params_.items()},
                          "raw": _disc(yte, p_raw), "cal": {**_disc(yte, p_cal), **calibration_slope_intercept(yte, p_cal)},
                          "at_05": {m: at05[m] for m in CLS_KEYS},
                          "at_thr": {m: atthr[m] for m in CLS_KEYS}})
            if rep == 0:
                oof_cal[te], oof_raw[te] = p_cal, p_raw
    return {"folds": folds, "oof_cal": oof_cal.tolist(), "oof_raw": oof_raw.tolist(), "n": n}


def run_benchmark(X, y, proto, progress=lambda m: None, cache_dir=None) -> dict:
    # cache key includes the data itself, so results from another dataset are never reused
    data_key = hashlib.sha256(pd.util.hash_pandas_object(X.assign(_y=y), index=False).values.tobytes()).hexdigest()[:12]
    cands = make_candidates(proto.seed, proto.fast_models)
    out = {}
    cdir = Path(cache_dir) if cache_dir else None
    if cdir:
        cdir.mkdir(parents=True, exist_ok=True)
    for name, (est, grid) in cands.items():
        cf = cdir / f"bench_{name}_{proto.digest()}_{data_key}.json" if cdir else None
        if cf and cf.exists():
            progress(f"{name}: loaded from cache")
            out[name] = json.loads(cf.read_text())
            continue
        out[name] = run_model(name, est, grid, X, y, proto, progress)
        if cf:
            cf.write_text(json.dumps(out[name]))
    return out
