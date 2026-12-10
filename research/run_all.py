"""One command to run the full research evaluation and write everything a manuscript needs.

    python -m research.run_all             # full protocol (about 10-40 minutes depending on your CPU)
    python -m research.run_all --quick     # reduced protocol to check that everything works (a few minutes)

Outputs (research_out/): protocol.json, results.json, figures/*.png, manifest.json (SHA-256 of every output),
environment.json. Everything is derived from the data file's hash and the protocol hash."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ml.data.loader import SEED, check_group_leakage, file_sha256, load_processed
from ml.envinfo import environment
from ml.features import TARGET
from research import analyses as A
from research.benchmark import CLS_KEYS, run_benchmark
from research.metrics_extra import delong_two_models
from research.protocol import QUICK, Protocol
from research.stats import holm, nb_interval, nb_ttest, wilcoxon_p

METRICS = [("cal", "auroc"), ("cal", "auprc"), ("cal", "brier"), ("cal", "logloss"), ("cal", "ece"), ("cal", "ece_mass"),
           ("cal", "slope"), ("cal", "intercept"), ("raw", "auroc"), ("raw", "brier"), ("raw", "ece"),
           ("at_thr", "sensitivity"), ("at_thr", "specificity"), ("at_thr", "precision"), ("at_thr", "f1"), ("at_thr", "false_negative_rate"),
           ("at_05", "sensitivity"), ("at_05", "specificity")]


UNBOUNDED = {"logloss", "slope", "intercept"}


def summarise(bench, proto, n):
    out = {}
    for name, b in bench.items():
        fs = b["folds"]
        ntr, nte = np.mean([f["n_train"] for f in fs]), np.mean([f["n_test"] for f in fs])
        out[name] = {"metrics": {f"{g}.{m}": nb_interval([f[g][m] for f in fs], ntr, nte, proto.alpha, None if m in UNBOUNDED else (0.0, 1.0)) for g, m in METRICS if all(m in f[g] for f in fs)},
                     "mean_threshold": float(np.mean([f["threshold"] for f in fs])), "n_folds": len(fs)}
    return out


def pick_primary(summary):
    return max(summary, key=lambda k: (round(summary[k]["metrics"]["cal.auroc"]["mean"], 6), summary[k]["metrics"]["at_thr.sensitivity"]["mean"]))


def pairwise(bench, proto, ref):
    rows = []
    fr = bench[ref]["folds"]
    for name, b in bench.items():
        if name == ref:
            continue
        d = [f["cal"]["auroc"] - g["cal"]["auroc"] for f, g in zip(b["folds"], fr)]
        ntr, nte = np.mean([f["n_train"] for f in fr]), np.mean([f["n_test"] for f in fr])
        iv = nb_interval(d, ntr, nte, proto.alpha)
        rows.append({"model": name, "reference": ref, "mean_auroc_difference": iv["mean"], "lo": iv["lo"], "hi": iv["hi"],
                     "p_nb": nb_ttest(d, ntr, nte)["p"], "p_wilcoxon": wilcoxon_p(d)})
    for key in ("p_nb", "p_wilcoxon"):
        adj = holm([r[key] for r in rows]) if rows else []
        for r, a in zip(rows, adj):
            r[key + "_holm"] = a
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/wdbc.csv")
    ap.add_argument("--out", default="research_out")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--allow-fallback-data", action="store_true", help="acquire data (labelled scikit-learn fallback if UCI is unreachable) when the CSV is missing")
    a = ap.parse_args(argv)
    proto = QUICK if a.quick else Protocol()
    out = Path(a.out); (out / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)  # noqa: E731

    if not Path(a.data).exists():
        from ml.data.acquire import acquire
        log("Data file missing; acquiring")
        acquire(Path(a.data).parent.parent / "raw", a.data, allow_fallback=a.allow_fallback_data, log=log)
    leak = check_group_leakage(a.data)
    df = load_processed(a.data)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    prov_path = Path(a.data).parent.parent / "raw" / "PROVENANCE.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    (out / "protocol.json").write_text(json.dumps({"protocol": proto.to_dict(), "hash": proto.digest()}, indent=2))  # written BEFORE results
    env = environment(); (out / "environment.json").write_text(json.dumps(env, indent=2))
    log(f"Protocol {proto.digest()} ({proto.n_repeats}x{proto.n_outer}-fold nested CV); data n={len(y)}, source: {prov.get('source', 'unknown')}")

    bench = run_benchmark(X, y, proto, log, cache_dir=out / "cache")
    summary = summarise(bench, proto, len(y))
    primary = pick_primary(summary)
    log(f"Primary model by pre-declared rule: {primary}")
    ref = "logistic_regression" if "logistic_regression" in bench else next(iter(bench))
    params = A._mode_params(bench[primary]["folds"])
    oof = np.array(bench[primary]["oof_cal"])
    thr = summary[primary]["mean_threshold"]

    delong = []
    for name in bench:
        if name != primary:
            r = delong_two_models(y.to_numpy(), oof, np.array(bench[name]["oof_cal"])); r["model"] = name; delong.append(r)
    pw = pairwise(bench, proto, ref)

    log("Calibration, decision curve, ROC"); cal = A.calibration_analysis(y.to_numpy(), oof, proto)
    dca = A.decision_curve(y.to_numpy(), oof, proto); roc = A.pooled_roc(y.to_numpy(), oof, proto)
    log("Subgroup strata"); strata = A.strata_analysis(X, y, oof, thr)
    log("Feature-group ablation"); abl = A.ablation(X, y, primary, params, proto)
    log("Measurement-noise robustness"); noise = A.noise_robustness(X, y, primary, params, proto)
    log("Learning curve"); lc = A.learning_curve(X, y, primary, params, proto)
    log("Label-permutation null test"); perm = A.permutation_null(X, y, primary, params, proto)
    log("Leakage demonstration"); leakd = A.leakage_demo(X, y, proto)

    results = {"protocol_hash": proto.digest(), "protocol": proto.to_dict(), "environment": env,
               "data": {"n": int(len(y)), "n_malignant": int(y.sum()), "n_benign": int((1 - y).sum()), "sha256": file_sha256(a.data),
                        "source": prov.get("source", "unknown"), "official": bool(prov.get("official")), "identifier_check": leak},
               "primary": primary, "primary_params": {k: str(v) for k, v in params.items()}, "reference": ref, "models": summary,
               "pairwise_vs_reference": pw, "delong_vs_primary": delong, "calibration": cal, "decision_curve": dca, "roc_pooled": roc,
               "strata": strata, "ablation": abl, "noise": noise, "learning_curve": lc, "permutation_test": perm, "leakage_demo": leakd,
               "limitations": ["Single dataset; no independent external validation.", "Cross-validation estimates are optimistic relative to new populations.",
                               "No demographic variables, so subgroup fairness cannot be assessed.", "Noise robustness is simulated, not measured inter-laboratory variability."]}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    try:
        from research.figures import make_figures
        make_figures(results, out / "figures")
    except Exception as e:  # figures are optional
        log(f"figures skipped: {e}")
    manifest = {str(p.relative_to(out)): file_sha256(p) for p in sorted(out.rglob("*")) if p.is_file() and "cache" not in p.parts and p.name != "manifest.json"}
    (out / "manifest.json").write_text(json.dumps({"protocol_hash": proto.digest(), "files": manifest}, indent=2))
    log(f"Done. Results in {out}/ (results.json, figures/, manifest.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
