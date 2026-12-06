import json

import numpy as np
import pandas as pd
import pytest

from ml.data.loader import split_data, validate_schema
from ml.evaluation.metrics import expected_calibration_error, threshold_metrics
from ml.features import FEATURES, TARGET
from ml.inference.predictor import Predictor
from ml.training.train import choose_threshold, select_model


def test_feature_count_and_order():
    assert len(FEATURES) == 30 and len(set(FEATURES)) == 30
    assert FEATURES[0] == "radius_mean" and FEATURES[10] == "radius_se" and FEATURES[20] == "radius_worst"


def test_schema_validation(dataset_csv):
    df = pd.read_csv(dataset_csv)
    validate_schema(df)
    assert df.shape == (569, 31) and df[TARGET].sum() == 212
    bad = df.copy(); bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        validate_schema(bad)
    with pytest.raises(ValueError):
        validate_schema(df[list(reversed(df.columns))])


def test_split_is_stratified_and_reproducible(dataset_csv):
    df = pd.read_csv(dataset_csv)
    a = split_data(df); b = split_data(df)
    assert a[1].index.equals(b[1].index)
    assert abs(a[3].mean() - df[TARGET].mean()) < 0.01
    assert set(a[0].index).isdisjoint(a[1].index)


def test_metrics_and_ece():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.4, 0.6, 0.9])
    m = threshold_metrics(y, p, 0.5)
    assert m["sensitivity"] == 1.0 and m["specificity"] == 1.0 and m["false_negative_rate"] == 0.0
    assert expected_calibration_error(y, p) < 0.5
    assert expected_calibration_error(y, y.astype(float)) == 0.0


def test_threshold_never_exceeds_default_and_meets_target():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200), np.ones(100)].astype(int)
    p = np.clip(np.r_[rng.normal(0.2, 0.15, 200), rng.normal(0.8, 0.15, 100)], 0, 1)
    t = choose_threshold(y, p)
    assert t <= 0.5 and threshold_metrics(y, p, t)["sensitivity"] >= 0.98


def test_selection_rule_prefers_sensitivity_within_tolerance():
    mk = lambda n, auc, sens, br: {"model": n, "metrics": {"roc_auc": {"mean": auc}, "sensitivity": {"mean": sens}, "brier": {"mean": br}}}  # noqa: E731
    rows = [mk("a", 0.990, 0.90, 0.05), mk("b", 0.987, 0.95, 0.06), mk("c", 0.95, 0.99, 0.01)]
    assert select_model(rows) == "b"


def test_artifacts_and_prediction(artifacts, dataset_csv):
    p = Predictor(artifacts)
    df = pd.read_csv(dataset_csv)
    row = df.iloc[0][FEATURES].to_dict()
    r1 = p.predict(row, explain=False); r2 = p.predict(row, explain=False)
    assert r1 == r2  # deterministic
    pm = r1["probabilities"]
    assert abs(pm["benign"] + pm["malignant"] - 1) < 1e-9 and 0 <= pm["malignant"] <= 1
    # key order of the input dict must not matter: features are re-ordered by name
    shuffled = dict(reversed(list(row.items())))
    assert p.predict(shuffled, explain=False)["probabilities"] == pm


def test_predictor_rejects_bad_input(artifacts):
    p = Predictor(artifacts)
    with pytest.raises(ValueError):
        p.predict({"radius_mean": 1.0}, explain=False)
    row = {f: 1.0 for f in FEATURES}; row["area_mean"] = float("nan")
    with pytest.raises(ValueError):
        p.predict(row, explain=False)


def test_ood_flags_extreme_input(artifacts, dataset_csv):
    p = Predictor(artifacts)
    row = pd.read_csv(dataset_csv).iloc[0][FEATURES].to_dict()
    row["area_mean"] = row["area_mean"] * 50
    r = p.predict(row, explain=False)
    assert "area_mean" in r["input_diagnostics"]["features_outside_training_range"]
    assert r["uncertainty"]["level"] == "elevated"


def test_calibration_and_evaluation_report(artifacts):
    ev = json.loads((artifacts / "evaluation.json").read_text())
    assert ev["calibration"]["selected"] in {"none", "sigmoid", "isotonic"}
    assert 0 < ev["threshold"]["value"] <= 0.5
    c = ev["test"]["at_threshold"]["confusion"]
    assert sum(c.values()) == ev["test"]["n"]


def test_reproducibility(dataset_csv, tmp_path):
    from ml.training.train import run

    run(dataset_csv, tmp_path / "a", fast=True); run(dataset_csv, tmp_path / "b", fast=True)
    a = json.loads((tmp_path / "a" / "evaluation.json").read_text())
    b = json.loads((tmp_path / "b" / "evaluation.json").read_text())
    assert a["test"]["at_threshold"]["roc_auc"] == b["test"]["at_threshold"]["roc_auc"]
    assert a["selected_model"] == b["selected_model"]


# ---------------- leakage guards ----------------
def test_every_candidate_scales_inside_the_pipeline():
    from sklearn.pipeline import Pipeline

    from ml.training.candidates import make_candidates

    for name, (est, _) in make_candidates(fast=False).items():
        assert isinstance(est, Pipeline) and est.steps[0][0] == "scaler", name


def test_scaler_is_fitted_on_training_fold_only(dataset_csv):
    from sklearn.model_selection import StratifiedKFold, cross_validate

    from ml.training.candidates import make_candidates

    df = pd.read_csv(dataset_csv)
    X, y = df[FEATURES], df[TARGET]
    cv = StratifiedKFold(3, shuffle=True, random_state=0)
    est = make_candidates(fast=True)["logistic_regression"][0]
    res = cross_validate(est, X, y, cv=cv, return_estimator=True)
    for (tr, _), m in zip(cv.split(X, y), res["estimator"]):
        np.testing.assert_allclose(m.named_steps["scaler"].mean_, X.iloc[tr].mean().to_numpy())
        assert not np.allclose(m.named_steps["scaler"].mean_, X.mean().to_numpy())


def test_group_leakage_guard(tmp_path):
    from ml.data.loader import check_group_leakage

    csv = tmp_path / "wdbc.csv"; csv.write_text("x\n")
    assert check_group_leakage(csv)["checked"] is False
    pd.DataFrame({"sample_id": [1, 2, 3]}).to_csv(tmp_path / "groups.csv", index=False)
    assert check_group_leakage(csv)["checked"] is True
    pd.DataFrame({"sample_id": [1, 1, 3]}).to_csv(tmp_path / "groups.csv", index=False)
    with pytest.raises(RuntimeError):
        check_group_leakage(csv)


# ---------------- conformal ----------------
def test_conformal_coverage_on_exchangeable_data():
    from ml.calibration.conformal import empirical_coverage, fit_conformal, prediction_set

    rng = np.random.default_rng(1)

    def draw(n):
        y = rng.integers(0, 2, n)
        p = np.clip(np.where(y == 1, rng.beta(5, 2, n), rng.beta(2, 5, n)), 1e-6, 1 - 1e-6)
        return y, p

    yc, pc = draw(4000); yt, pt = draw(20000)
    c = fit_conformal(yc, pc, alpha=0.1)
    cov = empirical_coverage(yt, pt, c)
    assert cov["coverage_benign"] >= 0.88 and cov["coverage_malignant"] >= 0.88
    assert set(prediction_set(0.5, c)) <= {"benign", "malignant"}


def test_conformal_edge_cases():
    from ml.calibration.conformal import fit_conformal, prediction_set

    c = fit_conformal(np.array([0, 1]), np.array([0.1, 0.9]), alpha=0.1)  # too few points -> always include
    assert c["q_benign"] is None and prediction_set(0.5, c) == ["benign", "malignant"]


def test_final_report_contains_conformal_and_tradeoff(artifacts):
    ev = json.loads((artifacts / "evaluation.json").read_text())
    cov = ev["test"]["conformal_coverage"]
    assert 0 <= cov["coverage"] <= 1 and cov["frac_singleton"] + cov["frac_both"] + cov["frac_empty"] == pytest.approx(1)
    assert ev["threshold"]["oof_tradeoff"] and ev["threshold"]["target_sensitivity"] == 0.98


def test_external_validation_refuses_incompatible_and_unconfirmed(artifacts, tmp_path):
    from ml.evaluation.external_validate import evaluate

    bad = tmp_path / "bad.csv"; pd.DataFrame({"a": [1]}).to_csv(bad, index=False)
    with pytest.raises(SystemExit):
        evaluate(bad, artifacts, "x", independent_confirmed=False)
    with pytest.raises(SystemExit):
        evaluate(bad, artifacts, "x", independent_confirmed=True)


def test_external_validation_rejects_overlap_with_training(artifacts, dataset_csv):
    from ml.evaluation.external_validate import evaluate

    with pytest.raises(SystemExit):
        evaluate(dataset_csv, artifacts, "same data", True, training_data=dataset_csv)
