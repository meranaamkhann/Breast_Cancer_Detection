"""Candidate models and (deliberately small) hyper-parameter grids.
Every candidate is a Pipeline so scaling is fitted inside each CV training fold only."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def _pipe(clf):
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def make_candidates(seed: int = 42, fast: bool = False) -> dict:
    lr = lambda: LogisticRegression(max_iter=5000, random_state=seed)  # noqa: E731
    svm = lambda: CalibratedClassifierCV(SVC(random_state=seed), method="sigmoid", cv=3)  # noqa: E731
    rf = lambda: RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)  # noqa: E731

    c = {
        "logistic_regression": (_pipe(lr()), {"clf__C": [0.01, 0.1, 1, 10]}),
        "svm_rbf": (_pipe(svm()), {"clf__estimator__C": [0.1, 1, 10], "clf__estimator__gamma": ["scale", 0.01]}),
        "random_forest": (_pipe(rf()), {"clf__max_depth": [None, 5], "clf__min_samples_leaf": [1, 3]}),
    }
    if fast:
        return c
    c["decision_tree"] = (_pipe(DecisionTreeClassifier(random_state=seed)),
                          {"clf__max_depth": [2, 3, 5], "clf__min_samples_leaf": [1, 5]})
    c["extra_trees"] = (_pipe(ExtraTreesClassifier(n_estimators=200, random_state=seed, n_jobs=1)),
                        {"clf__max_depth": [None, 5], "clf__min_samples_leaf": [1, 3]})
    c["gradient_boosting"] = (_pipe(GradientBoostingClassifier(random_state=seed)),
                              {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1],
                               "clf__max_depth": [2, 3]})
    try:
        from xgboost import XGBClassifier
        c["xgboost"] = (_pipe(XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=1)),
                        {"clf__n_estimators": [100, 300], "clf__max_depth": [2, 3],
                         "clf__learning_rate": [0.05, 0.1]})
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        c["lightgbm"] = (_pipe(LGBMClassifier(random_state=seed, verbose=-1, n_jobs=1)),
                         {"clf__n_estimators": [100, 300], "clf__num_leaves": [4, 8],
                          "clf__learning_rate": [0.05, 0.1]})
    except ImportError:
        pass
    members = [("lr", lr()), ("svm", svm()), ("rf", rf())]
    c["soft_voting"] = (_pipe(VotingClassifier(members, voting="soft")), {})
    c["stacking"] = (_pipe(StackingClassifier(members, final_estimator=LogisticRegression(max_iter=5000),
                                              cv=3)), {})
    return c
