"""Secondary analyses on the primary model: calibration, decision curves, subgroups, ablation,
measurement-noise robustness, learning curve, label-permutation null test, leakage demonstration."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.evaluation.metrics import threshold_metrics
from ml.features import FEATURES
from ml.training.candidates import make_candidates
from research.metrics_extra import (bootstrap_stat, calibration_slope_intercept, ece_equal_mass, net_benefit)
from research.stats import nb_interval


def _est(proto, name, params):
    est, _ = make_candidates(proto.seed, proto.fast_models)[name]
    return clone(est).set_params(**params)


def _mode_params(folds):
    """Most frequently selected hyper-parameters across outer folds (used for the secondary analyses)."""
    from collections import Counter
    c = Counter(tuple(sorted((k, str(v)) for k, v in f["best_params"].items())) for f in folds)
    best = c.most_common(1)[0][0]
    for f in folds:
        if tuple(sorted((k, str(v)) for k, v in f["best_params"].items())) == best:
            return f["best_params"]
    return folds[0]["best_params"]


def calibration_analysis(y, p, proto):
    prob_true, prob_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    si = calibration_slope_intercept(y, p)
    lo, hi = bootstrap_stat(y, p, lambda yy, pp: [calibration_slope_intercept(yy, pp)["slope"], calibration_slope_intercept(yy, pp)["intercept"]],
                            proto.n_boot, proto.seed)
    return {"prob_pred": prob_pred.tolist(), "prob_true": prob_true.tolist(), "slope": si["slope"], "intercept": si["intercept"],
            "slope_ci": [float(lo[0]), float(hi[0])], "intercept_ci": [float(lo[1]), float(hi[1])], "ece_mass": ece_equal_mass(y, p)}


def decision_curve(y, p, proto):
    ts = np.round(np.arange(0.02, 0.61, 0.02), 2)
    nb, nb_all = net_benefit(y, p, ts)
    lo, hi = bootstrap_stat(y, p, lambda yy, pp: net_benefit(yy, pp, ts)[0], proto.n_boot, proto.seed)
    return {"thresholds": ts.tolist(), "model": nb.tolist(), "model_lo": lo.tolist(), "model_hi": hi.tolist(),
            "treat_all": nb_all.tolist(), "treat_none": [0.0] * len(ts), "prevalence": float(np.mean(y))}


def pooled_roc(y, p, proto):
    fpr, tpr, _ = roc_curve(y, p)
    lo, hi = bootstrap_stat(y, p, lambda yy, pp: roc_auc_score(yy, pp), proto.n_boot, proto.seed)
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(roc_auc_score(y, p)), "auc_ci": [float(lo), float(hi)]}


def strata_analysis(X, y, p, thr):
    q = np.quantile(X["radius_mean"], [0.25, 0.5, 0.75])
    bins = np.digitize(X["radius_mean"], q)
    names = ["smallest quarter by mean radius", "second quarter", "third quarter", "largest quarter"]
    out = []
    for b in range(4):
        m = bins == b
        yy, pp = y.to_numpy()[m], np.asarray(p)[m]
        row = {"stratum": names[b], "n": int(m.sum()), "n_malignant": int(yy.sum())}
        if yy.sum() >= 5 and (len(yy) - yy.sum()) >= 5:
            row["auroc"] = float(roc_auc_score(yy, pp))
        tm = threshold_metrics(yy, pp, thr)
        row.update(sensitivity=tm["sensitivity"], specificity=tm["specificity"])
        out.append(row)
    return {"threshold": float(thr), "rows": out,
            "note": "Descriptive only; strata are small and class mix differs strongly by size."}


GROUPS = {"all 30": FEATURES, "mean only": [f for f in FEATURES if f.endswith("_mean")],
          "standard error only": [f for f in FEATURES if f.endswith("_se")], "worst only": [f for f in FEATURES if f.endswith("_worst")],
          "mean + worst": [f for f in FEATURES if not f.endswith("_se")]}


def ablation(X, y, name, params, proto):
    out = []
    k = proto.n_outer
    for g, cols in GROUPS.items():
        vals = []
        for rep in range(proto.n_repeats):
            cv = StratifiedKFold(k, shuffle=True, random_state=proto.seed + rep)
            vals += list(cross_val_score(_est(proto, name, params), X[cols], y, cv=cv, scoring="roc_auc"))
        n = len(y)
        iv = nb_interval(vals, n * (k - 1) / k, n / k, proto.alpha, (0.0, 1.0))
        out.append({"features": g, "n_features": len(cols), "auroc": iv["mean"], "lo": iv["lo"], "hi": iv["hi"]})
    return out


def noise_robustness(X, y, name, params, proto):
    """Train on clean data, test on test folds with multiplicative Gaussian noise (relative sd) - a stand-in for
    inter-lab measurement variability. Same noise draws for every model/level for comparability."""
    res = {lvl: [] for lvl in proto.noise_levels}
    sens = {lvl: [] for lvl in proto.noise_levels}
    for rep in range(proto.n_repeats):
        cv = StratifiedKFold(proto.n_outer, shuffle=True, random_state=proto.seed + rep)
        for k, (tr, te) in enumerate(cv.split(X, y)):
            m = _est(proto, name, params).fit(X.iloc[tr], y.iloc[tr])
            rng = np.random.default_rng(proto.seed + 7 * rep + k)
            z = rng.standard_normal(X.iloc[te].shape)
            for lvl in proto.noise_levels:
                Xn = np.clip(X.iloc[te].to_numpy() * (1 + lvl * z), 0, None)
                import pandas as pd
                p = m.predict_proba(pd.DataFrame(Xn, columns=FEATURES))[:, 1]
                res[lvl].append(roc_auc_score(y.iloc[te], p))
                sens[lvl].append(threshold_metrics(y.iloc[te], p, 0.5)["sensitivity"])
    n, kk = len(y), proto.n_outer
    out = []
    for lvl in proto.noise_levels:
        iv = nb_interval(res[lvl], n * (kk - 1) / kk, n / kk, proto.alpha, (0.0, 1.0))
        out.append({"relative_noise": lvl, "auroc": iv["mean"], "auroc_lo": iv["lo"], "auroc_hi": iv["hi"],
                    "sensitivity_at_0.5": float(np.mean(sens[lvl]))})
    return out


def learning_curve(X, y, name, params, proto):
    out = []
    for frac in proto.learning_fracs:
        vals = []
        for rep in range(proto.n_repeats):
            cv = StratifiedKFold(proto.n_outer, shuffle=True, random_state=proto.seed + rep)
            for k, (tr, te) in enumerate(cv.split(X, y)):
                rng = np.random.default_rng(proto.seed + k + rep)
                keep = np.concatenate([rng.choice(tr[y.iloc[tr] == c], max(2, int(round(frac * (y.iloc[tr] == c).sum()))), replace=False) for c in (0, 1)])
                m = _est(proto, name, params).fit(X.iloc[keep], y.iloc[keep])
                vals.append(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]))
        out.append({"train_fraction": frac, "n_train": int(round(frac * len(y) * (proto.n_outer - 1) / proto.n_outer)),
                    "auroc": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0})
    return out


def permutation_null(X, y, name, params, proto):
    """Is performance distinguishable from chance? Re-run CV with shuffled labels."""
    cv = StratifiedKFold(proto.n_outer, shuffle=True, random_state=proto.seed)
    est = _est(proto, name, params)
    obs = float(roc_auc_score(y, cross_val_predict(est, X, y, cv=cv, method="predict_proba")[:, 1]))
    rng = np.random.default_rng(proto.seed)
    null = []
    for _ in range(proto.n_perm):
        yp = y.sample(frac=1.0, random_state=int(rng.integers(1e9))).reset_index(drop=True)
        yp.index = y.index
        null.append(float(roc_auc_score(yp, cross_val_predict(est, X, yp, cv=cv, method="predict_proba")[:, 1])))
    null = np.array(null)
    return {"observed_auroc": obs, "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)), "null_max": float(null.max()),
            "p_value": float((1 + np.sum(null >= obs)) / (1 + len(null))), "n_permutations": len(null)}


def leakage_demo(X, y, proto):
    """Quantify optimism from the classic mistake (scaling on ALL data before CV) against the clean pipeline."""
    clean, leaky = [], []
    Xs = StandardScaler().fit_transform(X)  # the leak: statistics from test folds enter training
    for rep in range(proto.leak_repeats):
        cv = StratifiedKFold(proto.n_outer, shuffle=True, random_state=proto.seed + rep)
        clean.append(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), X, y, cv=cv, scoring="roc_auc").mean())
        leaky.append(cross_val_score(LogisticRegression(max_iter=5000), Xs, y, cv=cv, scoring="roc_auc").mean())
    d = np.array(leaky) - np.array(clean)
    return {"clean_auroc": float(np.mean(clean)), "leaky_auroc": float(np.mean(leaky)), "mean_difference": float(d.mean()),
            "difference_sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0, "repeats": len(d),
            "note": "Optimism from scaling before CV. On this dataset it is expected to be small; the point is that it is measured, not assumed."}
