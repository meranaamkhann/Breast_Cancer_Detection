// SYNTHETIC fixtures for UI tests only. These are not model results and are never shown outside tests.
import type { Evaluation, PredictResponse } from "./types";

export const predictResponse: PredictResponse = {
  prediction_id: null, model_version: "test-0", predicted_class: "malignant", decision_threshold: 0.3,
  probabilities: { benign: 0.1, malignant: 0.9 }, probability_note: "Model-estimated, not a probability of disease.",
  uncertainty: { level: "elevated", reasons: ["Some inputs lie outside the training range: area_mean"], basis: "heuristic" },
  input_diagnostics: {},
  conformal: { alpha: 0.1, prediction_set: ["malignant"], target_class_coverage: 0.9, note: "approximate" },
  explanation: { method: "SHAP", units: "probability points", base_value: 0.37,
    contributions: [{ feature: "area_worst", value: 2019, shap: 0.3, direction: "toward_malignant" },
                    { feature: "texture_mean", value: 10.4, shap: -0.05, direction: "toward_benign" }],
    other_features_sum: 0.28, n_other_features: 28, caveat: "Model behaviour, not causation." },
  disclaimer: "x",
};

export const evaluation = {
  model_version: "test-0", selected_model: "svm_rbf", selection_rule: "rule",
  nested_cv: [{ model: "svm_rbf", metrics: Object.fromEntries(["roc_auc", "pr_auc", "brier", "sensitivity", "specificity", "accuracy"].map((k) => [k, { mean: 0.9, std: 0.01 }])) }],
  calibration: { selected: "sigmoid", comparison: [{ method: "sigmoid", brier: 0.03, ece: 0.02 }], note: "n" },
  threshold: { policy: "p", value: 0.3, target_sensitivity: 0.98, oof_tradeoff: [{ threshold: 0.1, sensitivity: 1, specificity: 0.8 }, { threshold: 0.5, sensitivity: 0.9, specificity: 0.97 }] },
  test: { n: 10, n_malignant: 4, ci_95: {}, conformal_coverage: { target_coverage: 0.9, coverage: 0.9, coverage_benign: 0.9, coverage_malignant: 0.9, frac_singleton: 0.8, frac_both: 0.2, frac_empty: 0 },
    at_threshold: { sensitivity: 1, specificity: 0.9, roc_auc: 0.99, brier: 0.03, confusion: { tn: 5, fp: 1, fn: 0, tp: 4 } } },
  curves: { roc: { fpr: [0, 1], tpr: [0, 1] }, pr: { precision: [1, 0.5], recall: [0, 1] }, calibration: { prob_pred: [0.1, 0.9], prob_true: [0.1, 0.9] } },
  permutation_importance: [], limitations: ["Synthetic limitation"],
} as unknown as Evaluation;
