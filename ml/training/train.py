"""End-to-end training / validation / calibration / evaluation pipeline.

    python -m ml.training.train                 # full run
    python -m ml.training.train --fast          # reduced grid, for tests/smoke runs only

Protocol (see docs/METHODOLOGY.md):
 1. Stratified 80/20 split. The test set is used once, at the very end.
 2. Nested CV (inner 3-fold grid search, outer 5-fold) on TRAIN ONLY to compare models.
 3. Final model chosen by a pre-declared rule (below) from nested-CV results.
 4. Calibration method (none / Platt / isotonic) chosen by out-of-fold Brier on TRAIN.
 5. Decision threshold chosen from out-of-fold TRAIN predictions (sensitivity target).
 6. One evaluation on the test set, with stratified bootstrap CIs.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV, calibration_curve  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import make_scorer, precision_recall_curve, recall_score, roc_curve  # noqa: E402
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,  # noqa: E402
                                     cross_validate)

from ml.calibration.conformal import empirical_coverage, fit_conformal  # noqa: E402
from ml.data.loader import (SEED, check_group_leakage, file_sha256, load_processed,  # noqa: E402
                            split_data)
from ml.evaluation.metrics import (bootstrap_ci, probabilistic_metrics,  # noqa: E402
                                   threshold_metrics)
from ml.features import FEATURES  # noqa: E402
from ml.inference.ood import fit_ood_stats  # noqa: E402
from ml.training.candidates import make_candidates  # noqa: E402

SELECTION_RULE = (
    "Among models whose nested-CV ROC-AUC is within 0.005 of the best, choose the one with the "
    "highest nested-CV sensitivity (recall of malignant), then lowest nested-CV Brier score."
)
DEFAULT_TARGET_SENSITIVITY = 0.98  # a policy choice (favour avoiding false negatives), NOT derived from clinical cost data
CONFORMAL_ALPHA = 0.10


def threshold_policy(target: float) -> str:
    return (f"Highest threshold (<= 0.5) whose out-of-fold TRAINING sensitivity is >= {target}; chosen without "
            "using the test set. The target is a configurable policy choice, not derived from clinical cost data; "
            "see the trade-off table for alternatives.")
LIMITATIONS = [
    "Single, small (n=569), historical single-source dataset; no independent external validation.",
    "Features come from digitised fine-needle-aspirate images; not applicable to other modalities.",
    "Demographic/population composition of the data is not documented in detail; bias cannot be excluded.",
    "Bootstrap CIs reflect sampling variability on one held-out set, not performance in new populations.",
    "Conformal sets are approximate (out-of-fold scores) and carry no guarantee under distribution shift.",
    "Out-of-distribution flags are heuristics, not statistical guarantees.",
    "The model family was chosen by nested CV on the same training data later used for calibration/threshold.",
    "Not validated clinically; not a medical device.",
]


def _scorers():
    return {"roc_auc": "roc_auc", "pr_auc": "average_precision", "brier": "neg_brier_score",
            "sensitivity": "recall", "specificity": make_scorer(recall_score, pos_label=0),
            "accuracy": "accuracy"}


def nested_cv(candidates, X, y, seed, n_outer, progress=lambda m: None):
    outer = StratifiedKFold(n_outer, shuffle=True, random_state=seed)
    inner = StratifiedKFold(3, shuffle=True, random_state=seed + 1)
    rows = []
    for k, (name, (est, grid)) in enumerate(candidates.items(), 1):
        progress(f"Comparing models with nested cross-validation ({k}/{len(candidates)}): {name}")
        gs = GridSearchCV(est, grid, scoring="roc_auc", cv=inner, n_jobs=-1)
        res = cross_validate(gs, X, y, cv=outer, scoring=_scorers(), n_jobs=1)
        m = {}
        for k in _scorers():
            v = res[f"test_{k}"] * (-1 if k == "brier" else 1)
            m[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1))}
        rows.append({"model": name, "metrics": m})
        print(f"[nested-cv] {name:22s} AUC={m['roc_auc']['mean']:.4f} sens={m['sensitivity']['mean']:.4f}")
    return rows


def select_model(rows):
    best_auc = max(r["metrics"]["roc_auc"]["mean"] for r in rows)
    eligible = [r for r in rows if r["metrics"]["roc_auc"]["mean"] >= best_auc - 0.005]
    eligible.sort(key=lambda r: (-r["metrics"]["sensitivity"]["mean"], r["metrics"]["brier"]["mean"]))
    return eligible[0]["model"]


def choose_threshold(y, oof, target: float = DEFAULT_TARGET_SENSITIVITY):
    fpr, tpr, thr = roc_curve(y, oof)
    ok = np.where((tpr >= target) & np.isfinite(thr))[0]
    t = float(thr[ok[0]]) if len(ok) else 0.5  # roc thresholds are descending: first ok = highest
    return min(t, 0.5)


def _final_estimator(est, grid, method, seed):
    """Hyper-parameter search is part of the estimator, so every out-of-fold prediction used for
    calibration/threshold/conformal selection is produced by a model tuned ONLY on its own training fold."""
    gs = GridSearchCV(clone(est), grid, scoring="roc_auc",
                      cv=StratifiedKFold(3, shuffle=True, random_state=seed + 3), n_jobs=-1)
    return gs if method == "none" else CalibratedClassifierCV(gs, method=method, cv=3)


def run(data_path, out_dir, fast=False, seed=SEED, target_sensitivity=DEFAULT_TARGET_SENSITIVITY,
        use_mlflow=False, progress=lambda m: None):
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    leakage = check_group_leakage(data_path)
    df = load_processed(data_path)
    X_tr, X_te, y_tr, y_te = split_data(df, seed=seed)
    print(f"[split] train={len(X_tr)} test={len(X_te)} (test untouched until final evaluation) leakage={leakage}")

    candidates = make_candidates(seed, fast)
    progress("Splitting data (stratified 80/20; test set stays untouched)")
    rows = nested_cv(candidates, X_tr, y_tr, seed, 3 if fast else 5, progress)
    chosen = select_model(rows)
    est, grid = candidates[chosen]

    indicative = GridSearchCV(est, grid, scoring="roc_auc",
                              cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=-1).fit(X_tr, y_tr)
    print(f"[final] chosen={chosen} indicative params={indicative.best_params_}")

    progress("Calibrating probabilities and choosing the decision threshold")
    # --- calibration comparison: out-of-fold, tuning repeated inside each fold ---
    cal_cv = StratifiedKFold(5, shuffle=True, random_state=seed + 2)
    cal_rows, oofs = [], {}
    for method in ("none", "sigmoid", "isotonic"):
        oofs[method] = cross_val_predict(_final_estimator(est, grid, method, seed), X_tr, y_tr, cv=cal_cv,
                                         method="predict_proba")[:, 1]
        cal_rows.append({"method": method, **{k: v for k, v in probabilistic_metrics(y_tr, oofs[method]).items()
                                              if k in ("brier", "ece")}})
    cal_method = min(cal_rows, key=lambda r: r["brier"])["method"]
    oof = oofs[cal_method]

    # --- threshold + conformal from OOF TRAIN predictions of the final procedure ---
    thr = choose_threshold(y_tr, oof, target_sensitivity)
    fpr_o, tpr_o, thr_o = roc_curve(y_tr, oof)
    j = int(np.argmax(tpr_o - fpr_o))
    youden = float(min(thr_o[j], 1.0)) if np.isfinite(thr_o[j]) else None
    tradeoff = []
    for t in np.round(np.arange(0.05, 0.951, 0.05), 2):
        m = threshold_metrics(y_tr, oof, t)
        tradeoff.append({"threshold": float(t), "sensitivity": m["sensitivity"], "specificity": m["specificity"]})
    conformal = fit_conformal(y_tr, oof, CONFORMAL_ALPHA)

    progress("Fitting the final model")
    model = _final_estimator(est, grid, cal_method, seed).fit(X_tr, y_tr)
    progress("Evaluating once on the held-out test set")

    # --- single final evaluation on the test set ---
    p = model.predict_proba(X_te)[:, 1]
    test = {"n": int(len(y_te)), "n_malignant": int(y_te.sum()),
            "at_threshold": {**threshold_metrics(y_te, p, thr), **probabilistic_metrics(y_te, p)},
            "at_0.5": threshold_metrics(y_te, p, 0.5),
            "ci_95": bootstrap_ci(y_te, p, thr, n_boot=300 if fast else 2000, seed=seed)}
    test["conformal_coverage"] = empirical_coverage(y_te, p, conformal)
    fpr, tpr, _ = roc_curve(y_te, p)
    prec, rec, _ = precision_recall_curve(y_te, p)
    frac_pos, mean_pred = calibration_curve(y_te, p, n_bins=6, strategy="quantile")
    pi = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=5 if fast else 30,
                                random_state=seed)
    perm = sorted(({"feature": f, "mean": float(m), "std": float(s)}
                   for f, m, s in zip(FEATURES, pi.importances_mean, pi.importances_std)),
                  key=lambda r: -r["mean"])

    data_hash = file_sha256(data_path)
    version = f"0.1.0+{data_hash[:8]}"
    prov_path = Path(data_path).parent.parent / "raw" / "PROVENANCE.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {"source": "unknown"}

    evaluation = {
        "model_version": version, "selected_model": chosen, "mode": "quick" if fast else "full",
        "best_params_indicative": {k: str(v) for k, v in indicative.best_params_.items()},
        "leakage_check": leakage, "conformal": conformal,
        "selection_rule": SELECTION_RULE, "nested_cv": rows,
        "calibration": {"selected": cal_method, "comparison": cal_rows,
                        "note": "Out-of-fold on training data; hyper-parameters were tuned on the same data."},
        "threshold": {"policy": threshold_policy(target_sensitivity), "target_sensitivity": target_sensitivity,
                      "value": thr, "youden_threshold_oof": youden, "oof_tradeoff": tradeoff},
        "test": test,
        "curves": {"roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
                   "pr": {"precision": prec.tolist(), "recall": rec.tolist()},
                   "calibration": {"prob_pred": mean_pred.tolist(), "prob_true": frac_pos.tolist()}},
        "permutation_importance": perm, "limitations": LIMITATIONS,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    metadata = {
        "model_version": version, "selected_model": chosen, "calibration_method": cal_method,
        "decision_threshold": thr, "threshold_policy": threshold_policy(target_sensitivity),
        "conformal": conformal, "feature_order": FEATURES,
        "training_data_sha256": data_hash, "dataset_provenance": prov,
        "n_train": int(len(y_tr)), "random_seed": seed, "trained_at": evaluation["generated_at"],
        "library_versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
        "ood_stats": fit_ood_stats(X_tr), "uncertain_band": [0.1, 0.9],
    }
    joblib.dump(model, out / "model.joblib")
    from ml.envinfo import environment

    metadata["model_sha256"] = file_sha256(out / "model.joblib")
    metadata["environment"] = environment()
    X_tr.sample(min(100, len(X_tr)), random_state=seed).to_csv(out / "background.csv", index=False)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (out / "evaluation.json").write_text(json.dumps(evaluation, indent=2))
    _extras(out, X_tr, y_tr, X_te, y_te, seed)
    _figures(out / "figures", evaluation)
    if use_mlflow or os.getenv("MLFLOW_TRACKING_URI"):
        _log_mlflow(out, evaluation, metadata)
    print(f"[done] artifacts written to {out}  version={version}")
    return model, metadata, evaluation


def _extras(out: Path, X_tr, y_tr, X_te, y_te, seed):
    """insights.json (class separation, training data only) and examples.json (REAL held-out test rows for demos)."""
    mu0, mu1, sd, mx = X_tr[y_tr == 0].mean(), X_tr[y_tr == 1].mean(), X_tr.std(), X_tr.max()
    d = ((mu1 - mu0) / sd)
    order = d.abs().sort_values(ascending=False).index[:10]
    ins = [{"feature": f, "standardised_diff": float(d[f]), "benign_mean": float(mu0[f]), "malignant_mean": float(mu1[f]),
            "benign_norm": float(mu0[f] / mx[f]), "malignant_norm": float(mu1[f] / mx[f])} for f in order]
    (out / "insights.json").write_text(json.dumps({"class_separation": ins, "n_train": int(len(y_tr))}))
    rng = np.random.default_rng(seed)
    ex = []
    for lab, name in ((0, "benign"), (1, "malignant")):
        idx = rng.choice(np.where(y_te.to_numpy() == lab)[0], size=3, replace=False)
        for i in idx:
            ex.append({"label": name, "values": {f: float(X_te.iloc[i][f]) for f in FEATURES}})
    (out / "examples.json").write_text(json.dumps(ex))


def _log_mlflow(out: Path, ev, md):
    """Optional experiment tracking. Local file store unless MLFLOW_TRACKING_URI is set."""
    try:
        import mlflow
    except ImportError:
        print("[mlflow] not installed; skipping tracking")
        return
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment("onco-predict")
    with mlflow.start_run(run_name=ev["model_version"]):
        mlflow.log_params({"selected_model": ev["selected_model"], "calibration": md["calibration_method"],
                           "threshold": md["decision_threshold"], "seed": md["random_seed"],
                           "target_sensitivity": ev["threshold"]["target_sensitivity"],
                           "data_sha256": md["training_data_sha256"][:16]})
        t = ev["test"]["at_threshold"]
        mlflow.log_metrics({f"test_{k}": t[k] for k in ("roc_auc", "pr_auc", "brier", "ece", "sensitivity", "specificity")
                            if t.get(k) is not None})
        for r in ev["nested_cv"]:
            mlflow.log_metrics({f"ncv_{r['model']}_{k}": v["mean"] for k, v in r["metrics"].items()})
        mlflow.log_artifact(str(out / "evaluation.json")); mlflow.log_artifact(str(out / "metadata.json"))
        mlflow.log_artifacts(str(out / "figures"), artifact_path="figures")
    print("[mlflow] run logged")


def _figures(d: Path, ev):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # figures are optional; the app does not use the PNGs
        print(f"[figures] skipped (matplotlib unavailable: {e})")
        return
    c = ev["curves"]
    for name, x, y, xl, yl in [("roc", c["roc"]["fpr"], c["roc"]["tpr"], "False positive rate", "Sensitivity"),
                               ("pr", c["pr"]["recall"], c["pr"]["precision"], "Recall", "Precision")]:
        plt.figure(figsize=(4, 4)); plt.plot(x, y); plt.xlabel(xl); plt.ylabel(yl)
        plt.title(f"{name.upper()} (held-out test)"); plt.tight_layout(); plt.savefig(d / f"{name}.png", dpi=130); plt.close()
    plt.figure(figsize=(4, 4)); plt.plot([0, 1], [0, 1], "--", c="grey")
    plt.plot(c["calibration"]["prob_pred"], c["calibration"]["prob_true"], "o-")
    plt.xlabel("Mean predicted probability"); plt.ylabel("Observed fraction malignant")
    plt.title("Calibration (held-out test)"); plt.tight_layout(); plt.savefig(d / "calibration.png", dpi=130); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/wdbc.csv")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--target-sensitivity", type=float, default=DEFAULT_TARGET_SENSITIVITY)
    ap.add_argument("--mlflow", action="store_true", help="log the run to MLflow (needs `pip install mlflow`)")
    a = ap.parse_args()
    run(a.data, a.out, a.fast, target_sensitivity=a.target_sensitivity, use_mlflow=a.mlflow)
