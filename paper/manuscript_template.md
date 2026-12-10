> **AUTHORS' NOTE (delete before submission).** This draft is generated from `research_out/results.json`; every number and every data-dependent sentence comes from your run, so rerun the pipeline on the official UCI file (data used for this draft: {{official}}) before using any figure. Text marked **[AUTHORS: ...]** needs human writing, including the literature review: this template makes no claim of novelty, and none of its statements about prior work have been verified. It cannot substitute for **independent external validation**, which has not been performed. Venues that fit what this work actually is (a rigorous re-evaluation plus an open tool) include methods and reproducibility tracks, software or tool papers and education-focused venues; whether any accepts it is not something this repository can guarantee.

# A leakage-controlled evaluation of calibrated, explainable classifiers for breast cytology on the Wisconsin Diagnostic Breast Cancer dataset, with an open-source research tool

**[AUTHORS: names, affiliations, corresponding author]**

## Abstract

**Background.** Near-perfect accuracy on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset is routinely reported with small samples and single train/test splits; calibration, uncertainty and decision utility are less often examined. **[AUTHORS: support this with citations; do not keep it unsupported.]**

**Methods.** We evaluated {{n_models}} candidate models ({{models_list}}) on {{n}} samples ({{n_malignant}} malignant, {{prevalence}}) using {{repeats_txt}} of {{outer}}-fold nested cross-validation with {{inner}}-fold inner tuning. Scaling, hyper-parameter search, Platt calibration and decision-threshold selection were fitted inside training folds only. The protocol was fixed and hashed before analysis (`{{protocol_hash}}`). We report discrimination, calibration, decision-curve net benefit, conformal prediction sets, feature-group ablation, simulated measurement-noise robustness, a learning curve, a label-permutation test and a measurement of leakage.

**Results.** The primary model chosen by the pre-declared rule was {{primary}}. Its cross-validated ROC-AUC was {{auroc}} and its pooled out-of-fold ROC-AUC {{pooled_auc}}. {{pairwise_sentence}} The calibration slope was {{slope}}, i.e. {{slope_word}}. With the threshold set on training folds to target {{sens_target}} sensitivity, cross-validated sensitivity was {{sens_thr}} (target {{sens_met}}) and specificity {{spec_thr}}.

**Conclusions.** On this single public dataset the evaluated models perform strongly, but the estimates come from one source without external validation and do not demonstrate clinical readiness. **[AUTHORS: add one sentence on what the evidence supports for your specific contribution.]**

**Keywords:** breast cytology; fine-needle aspirate; calibration; decision curve analysis; conformal prediction; reproducibility.

## 1. Introduction

**[AUTHORS: write the introduction. Suggested structure: (i) clinical context of fine-needle aspiration cytology; (ii) the WDBC dataset and its feature extraction [@street1993; @wolberg1990]; (iii) evidence that evaluation practice affects reported performance (leakage, selection bias) [@cawley2010; @varma2006; @kapoor2023]; (iv) why calibration and decision utility matter for prediction models [@vancalster2019; @vickers2006]; (v) the specific gap and contribution of this paper. Every claim in (i)-(v) needs a verified citation.]**

## 2. Data

We used the WDBC dataset from the UCI Machine Learning Repository [@dua2019], obtained as {{official}}. It contains {{n}} samples ({{n_malignant}} malignant, {{n_benign}} benign) described by 30 numeric features: the mean, standard error and worst (mean of the three largest) values of ten nuclear measurements computed from digitised fine-needle-aspirate images [@street1993]. The processed file has SHA-256 prefix `{{data_sha}}`. We verified the schema, absence of missing and negative values, absence of exact duplicates and near-duplicates (nearest-neighbour check in standardised space) and, when sample identifiers were available, that no identifier repeats. The dataset carries no demographic or acquisition-site variables, so subgroup fairness and site effects cannot be assessed.

## 3. Methods

**Protocol.** Seeds, folds, candidates, thresholds and analyses were fixed in a protocol file and hashed (`{{protocol_hash}}`) before any result was computed. The master seed was {{seed}}.

**Candidate models.** {{models_list}}. Each is a pipeline whose first step is feature standardisation, so scaling statistics are learned from training folds only.

**Nested cross-validation.** For every outer fold ({{repeats_txt}} of {{outer}}-fold stratified cross-validation) we tuned hyper-parameters by {{inner}}-fold inner cross-validation maximising ROC-AUC, fitted a Platt-calibrated copy of the selected model on the training fold, and chose the decision threshold from cross-validated predictions inside the training fold: the highest threshold not exceeding 0.5 whose sensitivity reached {{sens_target}}. The untouched test fold was then scored. The primary model was selected by a rule fixed in advance: {{primary_rule}}.

**Metrics.** Discrimination: ROC-AUC and average precision. Calibration: Brier score, equal-mass expected calibration error, calibration slope and calibration-in-the-large [@vancalster2019]. Classification: sensitivity, specificity, precision, F1 and false-negative rate at 0.5 and at the training-fold threshold. Clinical utility: decision-curve net benefit [@vickers2006].

**Inference.** Fold results from repeated cross-validation are correlated, so intervals and paired tests use the Nadeau-Bengio variance correction [@nadeau2003]; intervals for proportions and AUC are truncated to [0, 1]. Pairwise comparisons against {{reference}} used the corrected paired t-test with Holm adjustment; DeLong's test on pooled out-of-fold predictions is reported as secondary. Bootstrap intervals used {{n_boot}} stratified resamples.

**Uncertainty.** Class-conditional split-conformal prediction sets were derived from out-of-fold scores [@vovk2005]; coverage is approximate in this construction and carries no guarantee under distribution shift. Input-quality flags (outside the training range, unusual feature combination via Mahalanobis distance) are heuristic.

**Secondary analyses.** Feature-group ablation; multiplicative Gaussian noise added to test features; a learning curve over training-set size; a label-permutation test ({{n_perm}} permutations); descriptive performance by tumour-size quarter; and a leakage demonstration that scales on all data before cross-validation.

**Explainability.** Model-agnostic Monte-Carlo Shapley values [@lundberg2017] explain the calibrated probability of the deployed model in the accompanying software; they describe model behaviour, not causation.

## 4. Results

**Primary comparison.** Table 1 gives the results. The primary model ({{primary}}) had cross-validated ROC-AUC {{auroc}}, average precision {{auprc}} and Brier score {{brier}}; pooled out-of-fold ROC-AUC was {{pooled_auc}}. {{pairwise_sentence}} {{delong_sentence}}

**Calibration.** Calibration slope was {{slope}}, i.e. {{slope_word}}; calibration-in-the-large was {{citl}}; equal-mass ECE was {{ece}}.

**Threshold behaviour.** The mean training-fold threshold was {{mean_threshold}}. At that policy, cross-validated sensitivity was {{sens_thr}} against a target of {{sens_target}} (target {{sens_met}} out of sample), specificity {{spec_thr}} and false-negative rate {{fnr}}.

**Decision curve.** {{dca_sentence}}

**Ablation, noise and sample size.** {{ablation_sentence}} {{noise_sentence}} {{learning_sentence}}

**Sanity checks.** {{perm_sentence}} {{leak_sentence}}

**External validation.** {{external_sentence}}

```{=latex}
\input{generated/tables.tex}
\begin{figure}[t]\centering
\includegraphics[width=.58\textwidth]{generated/figures/fig_auroc_forest.pdf}\hfill
\includegraphics[width=.36\textwidth]{generated/figures/fig_calibration.pdf}
\caption{Left: ROC-AUC with corrected 95\% intervals (primary model in red). Right: reliability of pooled out-of-fold probabilities.}\label{fig:main}
\end{figure}
\begin{figure}[t]\centering
\includegraphics[width=.48\textwidth]{generated/figures/fig_decision_curve.pdf}\hfill
\includegraphics[width=.48\textwidth]{generated/figures/fig_noise.pdf}
\caption{Left: decision curve (shaded: bootstrap interval). Right: ROC-AUC under simulated measurement noise.}\label{fig:dca}
\end{figure}
```

## 5. Software

An open-source application (CellSight) serves the evaluated pipeline as a research workbench: live predictions on per-measurement distribution rulers, calibrated probabilities, conformal sets, input-quality flags, Shapley explanations, a what-if curve, batch scoring, saved cases and a printable report. It is a research prototype, not a medical device, and displays a research-only disclaimer on every result. The model file is verified against a recorded SHA-256 checksum on load.

## 6. Discussion

**[AUTHORS: interpret the results above in context. Points the data bear on: how large differences between models are relative to the corrected intervals; whether simple models match complex ones; what the calibration slope implies for use of the probabilities; whether the sensitivity target was met out of sample and what that says about threshold selection on small data; what the ablation shows about the information in each feature group; how much (or little) leakage mattered here. Compare with prior work only with verified citations.]**

## 7. Limitations

{{limits}} The sensitivity target is a policy choice, not derived from clinical costs. Strata are small. Results use {{official}}. No claim is made about clinical performance.

## 8. Ethics, data and code availability

The study uses a public, de-identified dataset; no new patient data were collected. **[AUTHORS: confirm whether your institution requires an ethics statement for secondary analysis of public data.]** Data: UCI Machine Learning Repository (WDBC). Code, protocol, results and manifest: **[AUTHORS: repository URL and archived DOI]**. Environment: Python {{python}}; {{packages}}. Protocol hash `{{protocol_hash}}`; data hash `{{data_sha}}`.

## References
