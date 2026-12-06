"""Evaluate the SAVED model on a genuinely independent, schema-compatible dataset.

    python -m ml.evaluation.external_validate --csv other_site.csv --source "Hospital X, 2023, scanner Y" \
        --independent-confirmed --training-data data/processed/wdbc.csv

The script refuses to run when:
  * columns are not exactly the 30 WDBC feature names + `malignant` (incompatible datasets must not be force-fit),
  * the caller has not explicitly confirmed independence (--independent-confirmed),
  * >0 rows are identical to training rows (overlap means it is not independent).
It writes artifacts/external_validation.json, which the API/UI then display. No external dataset has been
evaluated by the author; until this file exists the app states that no external validation was performed."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ml.data.loader import file_sha256, validate_schema
from ml.evaluation.metrics import bootstrap_ci, probabilistic_metrics, threshold_metrics
from ml.features import FEATURES, TARGET
from ml.inference.ood import check_ood
from ml.inference.predictor import Predictor


def evaluate(csv, artifacts, source, independent_confirmed, training_data=None, n_boot=2000):
    if not independent_confirmed:
        raise SystemExit("Refusing: pass --independent-confirmed only if the data is truly independent "
                         "(different institution/time/acquisition), not a split of WDBC.")
    df = pd.read_csv(csv)
    if list(df.columns) != FEATURES + [TARGET]:
        raise SystemExit("Incompatible schema: columns must be exactly the 30 WDBC features in order + 'malignant'. "
                         "Do not pool or force-fit datasets with different feature definitions.")
    validate_schema(df)
    overlap = 0
    if training_data:
        tr = pd.read_csv(training_data)
        overlap = int(df[FEATURES].round(8).merge(tr[FEATURES].round(8).drop_duplicates(), how="inner").shape[0])
        if overlap:
            raise SystemExit(f"Refusing: {overlap} rows are identical to training rows; dataset is not independent.")
    pred = Predictor(artifacts)
    p = pred.model.predict_proba(df[FEATURES])[:, 1]
    thr = pred.metadata["decision_threshold"]
    ood = [check_ood(r, pred.metadata["ood_stats"], FEATURES)["is_ood_suspect"] for r in df[FEATURES].to_numpy(float)]
    y = df[TARGET].to_numpy()
    from ml.calibration.conformal import empirical_coverage

    res = {
        "source": source, "csv_sha256": file_sha256(csv), "model_version": pred.version,
        "evaluated_at": datetime.now(timezone.utc).isoformat(), "n": int(len(y)), "prevalence": float(y.mean()),
        "training_overlap_rows": overlap, "fraction_flagged_ood": float(sum(ood) / len(ood)),
        "metrics_at_saved_threshold": {**threshold_metrics(y, p, thr), **probabilistic_metrics(y, p)},
        "ci_95": bootstrap_ci(y, p, thr, n_boot=n_boot),
        "conformal_coverage": empirical_coverage(y, p, pred.metadata["conformal"]),
        "note": "Threshold and calibration were fixed on WDBC training data and NOT re-tuned on this dataset.",
    }
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--source", required=True, help="free-text provenance of the external data")
    ap.add_argument("--training-data", default="data/processed/wdbc.csv")
    ap.add_argument("--independent-confirmed", action="store_true")
    a = ap.parse_args()
    r = evaluate(a.csv, a.artifacts, a.source, a.independent_confirmed, a.training_data)
    Path(a.artifacts, "external_validation.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r["metrics_at_saved_threshold"], indent=2))
    sys.exit(0)
