"""Environment capture for reproducibility (recorded with every trained model and research run)."""
from __future__ import annotations

import platform
import sys
from importlib import metadata


def environment() -> dict:
    pk = {}
    for name in ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "matplotlib", "xgboost", "lightgbm"):
        try:
            pk[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(), "packages": pk}
