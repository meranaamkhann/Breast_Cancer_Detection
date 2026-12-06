"""Reproducible data acquisition from the official UCI repository.

    python -m ml.data.acquire                      # official UCI source only
    python -m ml.data.acquire --allow-sklearn-fallback   # explicit, labelled fallback

The raw file is preserved untouched in data/raw/. A processed CSV (no id column,
binary target, named columns) is written separately to data/processed/.
Provenance (source, URL, date, SHA-256, checks) is written to data/raw/PROVENANCE.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ml.data.loader import file_sha256, validate_schema
from ml.features import FEATURES, TARGET

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
UCI_PAGE = "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic"
EXPECTED = {"rows": 569, "benign": 357, "malignant": 212}


def parse_wdbc(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    raw = pd.read_csv(path, header=None, names=["id", "diagnosis"] + FEATURES)
    df = raw[FEATURES].copy()
    df[TARGET] = (raw["diagnosis"] == "M").astype(int)
    return df, raw["id"].rename("sample_id")


def from_sklearn() -> pd.DataFrame:
    from sklearn.datasets import load_breast_cancer

    b = load_breast_cancer()
    df = pd.DataFrame(b.data, columns=FEATURES)  # same column order as the UCI file
    df[TARGET] = 1 - b.target  # sklearn encodes malignant=0
    return df


def verify(df: pd.DataFrame) -> dict:
    validate_schema(df)
    counts = df[TARGET].value_counts().to_dict()
    report = {
        "rows": int(len(df)),
        "n_features": len(FEATURES),
        "benign": int(counts.get(0, 0)),
        "malignant": int(counts.get(1, 0)),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    report["matches_documented_counts"] = (
        report["rows"] == EXPECTED["rows"]
        and report["benign"] == EXPECTED["benign"]
        and report["malignant"] == EXPECTED["malignant"]
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--processed", default="data/processed/wdbc.csv")
    ap.add_argument("--allow-sklearn-fallback", action="store_true")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / "wdbc.data"
    prov = {"acquired_at_utc": datetime.now(timezone.utc).isoformat(), "dataset_page": UCI_PAGE}

    ids = None
    try:
        if not raw_path.exists():
            urllib.request.urlretrieve(UCI_URL, raw_path)
        df, ids = parse_wdbc(raw_path)
        prov.update(source="UCI Machine Learning Repository (official)", url=UCI_URL,
                    raw_sha256=file_sha256(raw_path))
    except Exception as exc:  # network failure, parse failure, ...
        print(f"[acquire] Could not obtain official UCI file: {exc}", file=sys.stderr)
        if not args.allow_sklearn_fallback:
            print("[acquire] Aborting. Download wdbc.data manually into data/raw/ or re-run "
                  "with --allow-sklearn-fallback (labelled, not identical-by-proof).", file=sys.stderr)
            return 1
        df = from_sklearn()
        prov.update(source="scikit-learn bundled copy of WDBC (FALLBACK; not verified against UCI)",
                    url=None, raw_sha256=None)
        print("[acquire] WARNING: using scikit-learn's bundled copy. This is recorded in provenance.")

    prov["checks"] = verify(df)
    prov["license"] = "CC BY 4.0 as listed on the UCI dataset page (verify on the page)"
    prov["citation"] = ("Wolberg, W., Mangasarian, O., Street, N., Street, W. (1993). "
                        "Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository.")
    out = Path(args.processed)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    if ids is not None:
        ids.to_frame().to_csv(out.with_name("groups.csv"), index=False)
    elif out.with_name("groups.csv").exists():
        out.with_name("groups.csv").unlink()
    prov["processed_path"] = str(out)
    prov["processed_sha256"] = file_sha256(out)
    (raw_dir / "PROVENANCE.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(prov["checks"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
