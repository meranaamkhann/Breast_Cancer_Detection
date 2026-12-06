"""Loading, schema validation and the single deterministic train/test split."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ml.features import FEATURES, TARGET

SEED = 42
TEST_SIZE = 0.2


def validate_schema(df: pd.DataFrame) -> None:
    if list(df.columns) != FEATURES + [TARGET]:
        raise ValueError("Unexpected columns or column order in processed dataset")
    if df.isna().any().any():
        raise ValueError("Dataset contains missing values")
    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains non-finite feature values")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Target must be binary 0/1")
    if (df[FEATURES] < 0).any().any():
        raise ValueError("Negative measurement found; WDBC features are non-negative")


def load_processed(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate_schema(df)
    return df


def split_data(df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SEED):
    """Stratified split. The test set is touched only for final evaluation."""
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=test_size, stratify=df[TARGET], random_state=seed
    )


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_groups(processed_csv: str | Path):
    """Sample/patient identifiers saved by acquire (None if unavailable, e.g. fallback data)."""
    p = Path(processed_csv).with_name("groups.csv")
    return pd.read_csv(p)["sample_id"] if p.exists() else None


def check_group_leakage(processed_csv: str | Path) -> dict:
    """Refuse to train if identifiers repeat: row-wise CV would then leak across folds.
    (WDBC ids are documented as sample codes; repeats would indicate multiple samples per patient.)"""
    g = load_groups(processed_csv)
    if g is None:
        return {"checked": False, "reason": "no identifier file; patient-level leakage cannot be assessed"}
    n_dup = int(g.duplicated(keep=False).sum())
    if n_dup:
        raise RuntimeError(f"{n_dup} rows share an identifier. Row-wise CV would leak; use group-aware CV "
                           "(StratifiedGroupKFold) before training.")
    return {"checked": True, "n_unique_ids": int(g.nunique()), "duplicate_id_rows": 0}
