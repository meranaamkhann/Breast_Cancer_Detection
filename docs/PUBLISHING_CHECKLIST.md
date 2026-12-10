# Publishing checklist (what the code does, and what only you can do)

Honest scope: this repository gives you a rigorous, reproducible evaluation and a manuscript scaffold. It cannot make a paper publishable by itself,
and no venue's acceptance can be promised. Publishability depends on your contribution claim, the evidence behind it, and your writing.

## Done by the code
- [x] Leakage-controlled repeated nested CV, corrected statistics, calibration, decision curves, ablation, noise, learning curve, permutation and leakage checks
- [x] Pre-declared, hashed protocol; environment capture; output manifest; deterministic quick run (tested)
- [x] Manuscript draft, tables, figures and TRIPOD+AI status generated from real results
- [x] Open-source licence, citation file, changelog, security notes, Docker

## Only you can do
1. [ ] **Run on the official UCI file** (not a fallback copy) with the **full protocol**: `python run.py --strict-data` then `python -m research.run_all`. Archive `research_out/`.
2. [ ] **Independent external validation.** Required for any claim beyond "within this dataset". You need a *different* source with the same 30 features computed comparably, biopsy-proven labels, and no row overlap with WDBC.
   I have not identified such a dataset and could not research one from this environment. Check candidates carefully: for example, WPBC (from the same group) reportedly shares the feature definitions but has a different outcome (recurrence), so it cannot validate *diagnosis*; datasets with different features are incompatible and must not be pooled.
   Collaborating with a clinical site is the realistic route. Then run `python -m ml.evaluation.external_validate --csv your.csv --source "..." --independent-confirmed` (it refuses schema mismatches and any training overlap) and rebuild the manuscript.
3. [ ] **State a contribution you can defend.** Plausible honest framings: a reproducibility/re-evaluation study, a calibration-and-utility analysis, an open tool/software paper, or an educational resource. Do not claim novel accuracy.
4. [ ] **Write the literature review** and verify every citation in `paper/references.bib` against the publisher record. The template's Background statement ("routinely reported...") is deliberately unsupported until you cite it.
5. [ ] Complete TRIPOD+AI items marked for authors (outcome definition, ethics, funding, conflicts, patient/public involvement).
6. [ ] Confirm whether your institution requires ethics review for secondary analysis of public data.
7. [ ] Archive the code (for example a tagged release with a DOI), set real authors in `CITATION.cff`, and put the repository URL in the manuscript.
8. [ ] Choose a venue whose scope matches (methods/reproducibility track, software/tool paper, education). Read its AI/software and data policies.
9. [ ] Do **not** describe the tool as diagnostic or clinically validated anywhere. Clinical use needs prospective multi-site validation and regulatory review.
