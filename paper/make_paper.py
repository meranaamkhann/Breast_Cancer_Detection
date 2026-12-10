"""Build manuscript artefacts from research_out/results.json.

    python -m paper.make_paper [--results research_out/results.json] [--out paper/generated]

Writes: numbers.tex (LaTeX macros), tables.tex (booktabs), tables.md, manuscript_draft.md (template with every number and every
data-dependent sentence filled from the results), TRIPOD_AI_status.md, and copies the figures. Nothing is typed by hand:
if a number is not in results.json it does not appear. Sections marked [AUTHORS: ...] need human writing."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def f3(x): return f"{x:.3f}"
def f2(x): return f"{x:.2f}"
def p100(x, d=1): return f"{100 * x:.{d}f}\\%" if False else f"{100 * x:.{d}f}%"
def fp(p): return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
def tex(s): return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
def nice(n): return n.replace("_", " ")


def ci(m, fmt=f3): return f"{fmt(m['mean'])} ({fmt(m['lo'])} to {fmt(m['hi'])})"


def external_sentence(ext) -> str:
    if not ext:
        return ("No independent external validation was performed. All estimates come from cross-validation within one dataset and therefore "
                "cannot be taken to describe performance in other populations, laboratories or imaging set-ups.")
    m, ci_ = ext["metrics_at_saved_threshold"], ext["ci_95"]
    return (f"The frozen model (threshold and calibration fixed on the development data) was evaluated on an independent dataset ({ext['source']}; n = {ext['n']}, "
            f"prevalence {100 * ext['prevalence']:.1f}%): ROC-AUC {m['roc_auc']:.3f} ({ci_['roc_auc'][0]:.3f} to {ci_['roc_auc'][1]:.3f}), sensitivity {100 * m['sensitivity']:.1f}% "
            f"({100 * ci_['sensitivity'][0]:.1f}% to {100 * ci_['sensitivity'][1]:.1f}%), specificity {100 * m['specificity']:.1f}% ({100 * ci_['specificity'][0]:.1f}% to {100 * ci_['specificity'][1]:.1f}%). "
            f"{100 * ext['fraction_flagged_ood']:.1f}% of rows were flagged as out-of-distribution.")


def tokens(r: dict, ext=None) -> dict:
    P = r["primary"]; M = r["models"][P]["metrics"]; d = r["data"]; pr = r["protocol"]
    pw = r["pairwise_vs_reference"]; cal = r["calibration"]; perm = r["permutation_test"]; leak = r["leakage_demo"]
    sig = [x for x in pw if x["p_nb_holm"] < 0.05]
    if pw and not sig:
        pairwise = (f"No model differed from {nice(r['reference'])} in ROC-AUC after Holm correction of the Nadeau-Bengio corrected paired t-test "
                    f"(smallest adjusted {fp(min(x['p_nb_holm'] for x in pw))}).")
    elif pw:
        pairwise = "After Holm correction, the following differed from " + nice(r["reference"]) + " in ROC-AUC: " + "; ".join(
            f"{nice(x['model'])} (mean difference {x['mean_auroc_difference']:+.3f}, adjusted {fp(x['p_nb_holm'])})" for x in sig) + "."
    else:
        pairwise = "Only one model was evaluated."
    dl = [x for x in r["delong_vs_primary"]]
    delong = ("DeLong tests on pooled out-of-fold predictions compared each model with the primary model: " + "; ".join(
        f"{nice(x['model'])} ({x['diff']:+.4f} AUC, {fp(x['p'])})" for x in dl) + ". These tests treat pooled predictions as independent and are secondary to the corrected cross-validation comparison.") if dl else ""
    slope = cal["slope"]
    calib = ("under-confident (slope above 1: predicted probabilities are too moderate)" if slope > 1.1 else
             "over-confident (slope below 1: predicted probabilities are too extreme)" if slope < 0.9 else "close to ideal")
    target = pr["target_sensitivity"]; sens_thr = M["at_thr.sensitivity"]["mean"]
    met = ("met" if sens_thr >= target else "not met")
    dca = r["decision_curve"]; nb_better = [t for t, m, a in zip(dca["thresholds"], dca["model"], dca["treat_all"]) if m > max(a, 0)]
    abl = {a["features"]: a for a in r["ablation"]}
    noise = {n["relative_noise"]: n for n in r["noise"]}; top = max(noise); 
    lc = r["learning_curve"]
    t = {
        "primary": nice(P), "reference": nice(r["reference"]), "n": d["n"], "n_malignant": d["n_malignant"], "n_benign": d["n_benign"],
        "prevalence": p100(d["n_malignant"] / d["n"]), "data_source": d["source"], "data_sha": d["sha256"][:16], "protocol_hash": r["protocol_hash"],
        "repeats": pr["n_repeats"], "repeats_txt": f"{pr['n_repeats']} repeat" + ("" if pr["n_repeats"] == 1 else "s"), "outer": pr["n_outer"], "inner": pr["n_inner"], "n_boot": pr["n_boot"], "n_perm": pr["n_perm"], "seed": pr["seed"],
        "n_models": len(r["models"]), "models_list": ", ".join(nice(k) for k in r["models"]),
        "auroc": ci(M["cal.auroc"]), "auprc": ci(M["cal.auprc"]), "brier": ci(M["cal.brier"]), "ece": ci(M["cal.ece_mass"]),
        "slope": f"{f2(slope)} (95% bootstrap interval {f2(cal['slope_ci'][0])} to {f2(cal['slope_ci'][1])})", "slope_word": calib,
        "citl": f"{f2(cal['intercept'])} ({f2(cal['intercept_ci'][0])} to {f2(cal['intercept_ci'][1])})",
        "sens_thr": ci(M["at_thr.sensitivity"], lambda x: p100(x)), "spec_thr": ci(M["at_thr.specificity"], lambda x: p100(x)),
        "sens_target": p100(target, 0), "sens_met": met, "mean_threshold": f2(r["models"][P]["mean_threshold"]),
        "fnr": ci(M["at_thr.false_negative_rate"], lambda x: p100(x)),
        "pooled_auc": f"{f3(r['roc_pooled']['auc'])} ({f3(r['roc_pooled']['auc_ci'][0])} to {f3(r['roc_pooled']['auc_ci'][1])})",
        "pairwise_sentence": pairwise, "delong_sentence": delong,
        "dca_sentence": (f"The model had higher net benefit than both treat-all and treat-none at {len(nb_better)} of {len(dca['thresholds'])} thresholds between "
                         f"{dca['thresholds'][0]:.2f} and {dca['thresholds'][-1]:.2f}" + (f" (from {min(nb_better):.2f} to {max(nb_better):.2f})." if nb_better else ".")),
        "ablation_sentence": (f"Using only mean features gave ROC-AUC {f3(abl['mean only']['auroc'])}, only standard-error features {f3(abl['standard error only']['auroc'])}, "
                              f"only worst-value features {f3(abl['worst only']['auroc'])}, and all 30 features {f3(abl['all 30']['auroc'])}."),
        "noise_sentence": (f"With {noise[top]['relative_noise'] * 100:.0f}% multiplicative measurement noise added to test features, ROC-AUC changed from "
                           f"{f3(noise[min(noise)]['auroc'])} to {f3(noise[top]['auroc'])}."),
        "learning_sentence": f"ROC-AUC rose from {f3(lc[0]['auroc'])} with {lc[0]['n_train']} training samples to {f3(lc[-1]['auroc'])} with {lc[-1]['n_train']}.",
        "perm_sentence": (f"With labels permuted ({perm['n_permutations']} permutations) cross-validated ROC-AUC averaged {f3(perm['null_mean'])} (maximum {f3(perm['null_max'])}) "
                          f"against {f3(perm['observed_auroc'])} observed; the permutation p-value was {perm['p_value']:.4f} (the smallest attainable value with this many permutations is {1 / (1 + perm['n_permutations']):.4f})."),
        "leak_sentence": (f"Scaling on all data before cross-validation (a common leak) changed ROC-AUC by {leak['mean_difference']:+.4f} "
                          f"(SD {leak['difference_sd']:.4f} over {leak['repeats']} repeats) relative to the leakage-free pipeline."),
        "external_sentence": external_sentence(ext), "limits": " ".join(r["limitations"]), "primary_rule": r["protocol"]["primary_rule"],
        "official": "official UCI file" if d["official"] else "scikit-learn's bundled copy of WDBC (the UCI download was unavailable); rerun with the official file before submission",
        "python": r["environment"]["python"], "packages": ", ".join(f"{k} {v}" for k, v in r["environment"]["packages"].items()),
    }
    return {k: str(v) for k, v in t.items()}


def numbers_tex(t: dict) -> str:
    keys = {"primary": "PrimaryModel", "n": "NTotal", "n_malignant": "NMalignant", "n_benign": "NBenign", "auroc": "AurocPrimary", "auprc": "AuprcPrimary", "brier": "BrierPrimary",
            "sens_thr": "SensAtThreshold", "spec_thr": "SpecAtThreshold", "sens_target": "SensTarget", "slope": "CalSlope", "citl": "CalIntercept", "pooled_auc": "PooledAuc",
            "protocol_hash": "ProtocolHash", "data_sha": "DataHash", "repeats": "NRepeats", "outer": "NOuter", "inner": "NInner", "n_boot": "NBoot", "n_perm": "NPerm"}
    return "% Generated by paper/make_paper.py from results.json - do not edit by hand\n" + "".join(
        f"\\newcommand{{\\{m}}}{{{tex(t[k])}}}\n" for k, m in keys.items())


def tables(r: dict):
    rows = []
    for n, v in r["models"].items():
        m = v["metrics"]; pw = next((x for x in r["pairwise_vs_reference"] if x["model"] == n), None)
        rows.append((n, ci(m["cal.auroc"]), f3(m["cal.auprc"]["mean"]), f3(m["cal.brier"]["mean"]), f3(m["cal.ece_mass"]["mean"]), f2(m["cal.slope"]["mean"]),
                     p100(m["at_thr.sensitivity"]["mean"]), p100(m["at_thr.specificity"]["mean"]), "reference" if n == r["reference"] else (f"{pw['p_nb_holm']:.3f}" if pw else "")))
    head = ["Model", "ROC-AUC (95% CI)", "AUPRC", "Brier", "ECE", "Cal. slope", "Sens.", "Spec.", "Adj. p vs ref."]
    t1 = (r"\begin{table}[t]\centering\small\caption{Repeated nested cross-validation (" + f"{r['protocol']['n_repeats']}x{r['protocol']['n_outer']}-fold). Calibrated models; sensitivity and specificity at a threshold set on training folds only (target sensitivity "
          + f"{round(100 * r['protocol']['target_sensitivity'])}" + r"\%). Intervals use the Nadeau--Bengio correction and are truncated to [0,1]. Adjusted p: Holm-corrected corrected-t test against the reference model.}\label{tab:models}" + "\n\\begin{tabular}{lllllllll}\\toprule\n"
          + " & ".join(tex(h) for h in head) + r" \\\midrule" + "\n" + "\n".join(" & ".join([tex(nice(x[0]))] + [tex(c) for c in x[1:]]) + r" \\" for x in rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    abl = r["ablation"]
    t2 = (r"\begin{table}[t]\centering\small\caption{Feature-group ablation (primary model).}\label{tab:ablation}\begin{tabular}{lrl}\toprule Features & $n$ & ROC-AUC (95\% CI)\\\midrule" + "\n"
          + "\n".join(f"{tex(a['features'])} & {a['n_features']} & {f3(a['auroc'])} ({f3(a['lo'])} to {f3(a['hi'])}) \\\\" for a in abl) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    st = r["strata"]["rows"]
    t3 = (r"\begin{table}[t]\centering\small\caption{Descriptive performance by tumour size quarter (pooled out-of-fold predictions). Small strata; interpret with caution.}\label{tab:strata}\begin{tabular}{lrrrr}\toprule Stratum & $n$ & Malignant & Sens. & Spec.\\\midrule" + "\n"
          + "\n".join(f"{tex(s['stratum'])} & {s['n']} & {s['n_malignant']} & {tex(p100(s['sensitivity'], 0)) if s['sensitivity'] is not None else 'n/a'} & {tex(p100(s['specificity'], 0)) if s['specificity'] is not None else 'n/a'} \\\\" for s in st) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join([nice(x[0])] + list(x[1:])) + " |" for x in rows]
    md += ["", "Ablation: " + "; ".join(f"{a['features']} {f3(a['auroc'])}" for a in abl), "", "Strata: " + "; ".join(f"{s['stratum']} (n={s['n']}, malignant={s['n_malignant']})" for s in st)]
    return t1 + "\n" + t2 + "\n" + t3, "\n".join(md)


TRIPOD = [("Title identifies a prediction-model study; population and outcome", "authors"), ("Source of data (UCI WDBC), dates, provenance, licence", "auto"),
          ("Participants/eligibility and setting", "authors (the source gives limited detail)"), ("Outcome definition (biopsy-proven diagnosis)", "authors"),
          ("Predictors: 30 digitised FNA nuclear features", "auto"), ("Sample size justification", "authors (fixed public dataset; see learning curve)"),
          ("Missing data handling", "auto (none present; schema check rejects missing values)"), ("Model-building: algorithms, tuning, pre-processing inside folds", "auto"),
          ("Validation: repeated nested CV, held-out folds, no leakage guards", "auto"), ("Performance: discrimination, calibration, classification, decision curve", "auto"),
          ("Uncertainty: intervals, conformal sets, OOD flags", "auto"), ("Fairness / subgroup performance", "partial: only tumour-size strata; no demographics available"),
          ("External validation on independent data", "NOT DONE - required before any claim of generalisability"), ("Model availability, code, data, environment", "auto"),
          ("Limitations and intended use", "authors (draft provided)"), ("Ethics statement, funding, conflicts of interest", "authors"), ("Patient and public involvement", "authors")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="research_out/results.json")
    ap.add_argument("--out", default=str(HERE / "generated"))
    ap.add_argument("--external", default="artifacts/external_validation.json", help="optional output of ml.evaluation.external_validate")
    ap.add_argument("--build-pdf", action="store_true", help="render with pandoc + latexmk (needs both installed)")
    a = ap.parse_args(argv)
    r = json.loads(Path(a.results).read_text())
    out = Path(a.out); (out / "figures").mkdir(parents=True, exist_ok=True)
    ext = json.loads(Path(a.external).read_text()) if a.external and Path(a.external).exists() else None
    t = tokens(r, ext)
    (out / "numbers.tex").write_text(numbers_tex(t))
    tt, tm = tables(r)
    (out / "tables.tex").write_text("% Generated from results.json\n" + tt); (out / "tables.md").write_text(tm + "\n")
    tmpl = (HERE / "manuscript_template.md").read_text()
    draft = re.sub(r"\{\{(\w+)\}\}", lambda m: t[m.group(1)], tmpl)
    missing = re.findall(r"\{\{\w+\}\}", draft)
    assert not missing, f"unresolved tokens: {missing}"
    (out / "manuscript_draft.md").write_text(draft.replace("{{TABLES}}", tm))
    items = [(i, "auto (frozen-model evaluation reported; check independence yourself)" if (ext and i.startswith("External")) else s) for i, s in TRIPOD]
    (out / "TRIPOD_AI_status.md").write_text("# TRIPOD+AI reporting status (auto-generated)\n\n" + "\n".join(f"- [{'x' if s.startswith('auto') else ' '}] {i} - **{s}**" for i, s in items) + "\n")
    figs = Path(a.results).parent / "figures"
    if figs.exists():
        for f in figs.glob("*"):
            shutil.copy(f, out / "figures" / f.name)
    print(f"wrote {out}/ (numbers.tex, tables.tex, tables.md, manuscript_draft.md, TRIPOD_AI_status.md)")
    if a.build_pdf:
        import subprocess
        body = out / "body.tex"
        md = (out / "manuscript_draft.md").read_text().splitlines()
        title = next((l[2:].strip() for l in md if l.startswith("# ")), "Manuscript")
        (out / "title.tex").write_text("\\newcommand{\\papertitle}{" + tex(title) + "}\n")
        (out / "_body.md").write_text("\n".join(l for l in md if not l.startswith("# ")) + "\n")
        subprocess.run(["pandoc", str(out / "_body.md"), "-f", "markdown", "-t", "latex", "--natbib", "--shift-heading-level-by=-1", "-o", str(body)], check=True)
        # pandoc emits \citep for [@key]; strip the raw `References` heading (bibliography is added by main.tex)
        txt = body.read_text().replace("\\section{References}\\label{references}", "")
        body.write_text(txt)
        subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=HERE, check=True, capture_output=True)
        print(f"built {HERE / 'main.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
