# Methodology

1. **Split:** stratified 80/20 (seed 42). Test set used once at the end.
2. **Preprocessing:** `StandardScaler` inside every sklearn `Pipeline`, so it is fitted on training folds only. No feature selection
   (30 correlated features are handled by regularisation/ensembles; selection would add leakage risk for little benefit).
   No outlier removal: extreme values in this dataset are largely clinically meaningful (large malignant nuclei).
3. **Models:** logistic regression, RBF-SVM, decision tree, random forest, extra trees, gradient boosting, XGBoost / LightGBM (if installed),
   soft voting, stacking. SVM probabilities come from `CalibratedClassifierCV` (sklearn deprecated `SVC(probability=True)`).
4. **Model comparison:** nested CV on the training set - outer 5-fold, inner 3-fold `GridSearchCV` (scoring ROC-AUC).
5. **Selection rule (declared before looking at results):** among models within 0.005 nested-CV ROC-AUC of the best, take highest
   nested-CV sensitivity, then lowest Brier. Interpretability/compute are tie-breakers discussed in MODEL_CARD.
6. **Calibration:** none vs Platt (`sigmoid`) vs isotonic, compared by out-of-fold Brier on training data. The grid search is part of the estimator
   (`CalibratedClassifierCV(GridSearchCV(...))`), so every out-of-fold prediction comes from a model tuned only on its own training fold.
   Residual caveat: the model *family* was chosen by nested CV on the same training data.
7. **Threshold:** highest threshold <= 0.5 giving out-of-fold training sensitivity >= target (default 0.98, `--target-sensitivity`). The target is a *policy choice*
   favouring fewer false negatives, not derived from clinical cost data; the full sensitivity/specificity trade-off and the Youden threshold are saved and plotted. Never tuned on the test set.
8. **Final evaluation:** one pass on the test set; stratified bootstrap (2000 resamples) percentile 95% CIs.
   ECE = equal-width 10-bin weighted |observed - predicted|.
9. **Explainability:** model-agnostic Monte-Carlo Shapley values (the quantity SHAP estimates; `ml/explainability/shapley.py`) over the *calibrated* malignant probability of the saved model, with 8 background rows and antithetic permutations. Additivity (base + contributions = model output) is exact by construction and unit-tested; permutation importance (ROC-AUC drop) is computed on the test set. Values describe the model, not causation.
10. **Uncertainty:** (a) class-conditional split-conformal prediction sets (alpha=0.10) from the out-of-fold scores - per-class coverage is guaranteed under
    exchangeability and approximate in this cross-conformal-style construction; empirical test-set coverage is reported; no guarantee under distribution shift.
    (b) OOD / indeterminate flags are heuristic only - probability in (0.1, 0.9); inputs beyond training min/max +/-10% of range;
    Mahalanobis distance (Ledoit-Wolf covariance) above the 99th percentile of training distances. These are not statistical guarantees.
11. **Reproducibility:** fixed seeds; model version = `0.1.0+<first 8 chars of processed-data SHA-256>`.
12. **Leakage guards:** scaler fitted inside each fold (unit-tested by comparing fitted scaler means to training-fold means); identifier-repeat guard; test set
    used once; threshold/calibration/conformal derived from training-only out-of-fold predictions.
13. **Quick vs full:** the first run uses a quick 3-candidate comparison (logistic regression, RBF-SVM, random forest) so the app starts fast; `python run.py --full --retrain` runs all candidates (8, plus XGBoost and LightGBM if installed). The mode is recorded in `evaluation.json` and shown in the UI.
