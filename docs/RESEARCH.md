# Research evaluation

`python -m research.run_all` runs a pre-declared evaluation protocol and writes everything a manuscript needs to `research_out/`.
Use `--quick` first (a few minutes) to check that your machine and data work, then run the full protocol (10 to 40 minutes, depending on CPU).

## What it does, and the question each part answers
| Part | Question | Method |
|---|---|---|
| Protocol | Could choices have been made after seeing results? | `protocol.json` is written and hashed before any result; every output carries the hash |
| Repeated nested CV | How well does each model generalise *within* this dataset? | R repeats x K outer folds; tuning, Platt calibration and threshold choice all inside training folds |
| Corrected inference | Are differences real, or noise from overlapping folds? | Nadeau-Bengio variance correction; Holm-adjusted paired t-tests vs a reference; Wilcoxon as a check; DeLong on pooled out-of-fold predictions |
| Calibration | Can the probabilities be read as probabilities? | Calibration slope and intercept (bootstrap CIs), equal-mass ECE, Brier, reliability curve |
| Decision curve | Does using the model beat treating everyone or no one? | Net benefit across thresholds with bootstrap interval |
| Threshold policy | Does a sensitivity target chosen on training data hold out of sample? | Reports achieved sensitivity against the target |
| Ablation | Which feature groups carry the signal? | mean / standard error / worst / combinations |
| Noise robustness | Is it brittle to measurement variation? | Multiplicative Gaussian noise on test features (simulated, not real inter-lab variation) |
| Learning curve | Is the dataset big enough? | ROC-AUC vs training size |
| Permutation test | Is performance distinguishable from chance? | Label permutation null |
| Leakage demonstration | How much would the classic mistake inflate results? | Scaling before CV vs inside CV |
| Strata | Does performance vary by tumour size? | Descriptive only (small cells) |

## Outputs
`results.json` (all numbers), `figures/*.png|pdf`, `protocol.json`, `environment.json`, `manifest.json` (SHA-256 of every output). Long runs resume from `research_out/cache/` if interrupted.

## Statistics notes (so a reviewer cannot be surprised)
- Intervals for AUC and proportions are **truncated to [0, 1]** and flagged; the Nadeau-Bengio correction inflates variance by (1/J + n_test/n_train).
- A calibration slope above 1 means predictions are **under-confident** (too moderate); below 1, over-confident. With near-perfect separation the slope is unstable and its interval wide; report it anyway.
- The permutation p-value is `(1 + #null >= observed)/(1 + n)`; its minimum is `1/(1+n)`. State it as "p < 1/(1+n)", not "p = 0".
- Sensitivity at the training-fold threshold usually falls short of the training target out of sample. This is a finding to report.
- Pooled DeLong tests treat pooled predictions as independent and are secondary.

## Unit-tested
Calibration slope/intercept recover known values; equal-mass ECE; net benefit against hand calculation; DeLong against sklearn AUC *and* an independent bootstrap SE; Holm against a worked example; interval truncation; protocol hash sensitivity; full quick run completeness and bit-for-bit determinism; manuscript traceability and LaTeX safety.

## Manuscript draft
`python -m paper.make_paper --build-pdf` writes `paper/generated/` (numbers, tables, figures, `manuscript_draft.md`, `TRIPOD_AI_status.md`) and, with pandoc and LaTeX installed, `paper/main.pdf`.
Every number and every data-dependent sentence comes from `results.json`; sections marked **[AUTHORS: ...]** need you. The template makes no novelty claim and verifies no literature statement.
