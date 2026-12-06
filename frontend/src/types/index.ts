export interface Contribution { feature: string; value: number; shap: number; direction: string }
export interface PredictResponse {
  prediction_id: string | null; model_version: string; predicted_class: "benign" | "malignant";
  decision_threshold: number; probabilities: { benign: number; malignant: number }; probability_note: string;
  uncertainty: { level: string; reasons: string[]; basis: string }; input_diagnostics: Record<string, unknown>;
  conformal: { alpha: number; prediction_set: string[]; target_class_coverage: number; note: string };
  explanation: { method?: string; units?: string; base_value?: number; contributions?: Contribution[]; other_features_sum?: number; n_other_features?: number; caveat?: string; unavailable?: string } | null;
  disclaimer: string;
}
export interface ExternalValidation {
  source: string; n: number; prevalence: number; fraction_flagged_ood: number; note: string;
  metrics_at_saved_threshold: Record<string, number>; ci_95: Record<string, [number, number]>;
}
export interface Ci { [k: string]: [number, number] }
export interface Evaluation {
  model_version: string; selected_model: string; selection_rule: string;
  nested_cv: { model: string; metrics: Record<string, { mean: number; std: number }> }[];
  calibration: { selected: string; comparison: { method: string; brier: number; ece: number }[]; note: string };
  threshold: { policy: string; value: number; target_sensitivity: number; oof_tradeoff: { threshold: number; sensitivity: number; specificity: number }[] };
  test: { n: number; n_malignant: number; ci_95: Ci;
    conformal_coverage: { target_coverage: number; coverage: number; coverage_benign: number; coverage_malignant: number; frac_singleton: number; frac_both: number; frac_empty: number };
    at_threshold: Record<string, number> & { confusion: { tn: number; fp: number; fn: number; tp: number } } };
  curves: { roc: { fpr: number[]; tpr: number[] }; pr: { precision: number[]; recall: number[] };
    calibration: { prob_pred: number[]; prob_true: number[] } };
  permutation_importance: { feature: string; mean: number; std: number }[]; limitations: string[];
}
export interface FeatureRange { min: number; max: number; mean: number }
export interface ModelInfo {
  feature_ranges: Record<string, FeatureRange>;
  model_name: string; model_version: string; calibration_method: string; decision_threshold: number; threshold_policy: string;
  training_dataset: { name: string; provenance: { source?: string }; sha256: string; n_train: number };
  limitations: string[]; disclaimer: string;
}
export interface GlobalShap {
  method: string; units: string; n_samples: number; max_additivity_error: number;
  mean_abs: { feature: string; mean_abs_shap: number }[];
  beeswarm: { feature: string; shap: number[]; feature_norm: number[] }[];
  permutation_importance: { feature: string; mean: number; std: number }[];
}
