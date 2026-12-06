"""EDA: figures + JSON summary. python -m ml.data.eda"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ml.data.loader import check_group_leakage, load_processed  # noqa: E402
from ml.features import FEATURES, TARGET  # noqa: E402


def main(data, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    df = load_processed(data)
    corr = df[FEATURES].corr()
    vif = np.diag(np.linalg.pinv(corr.to_numpy()))  # VIF_i = [R^-1]_ii
    q1, q3 = df[FEATURES].quantile(0.25), df[FEATURES].quantile(0.75)
    iqr = q3 - q1
    outliers = ((df[FEATURES] < q1 - 1.5 * iqr) | (df[FEATURES] > q3 + 1.5 * iqr)).sum()
    pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
    t = df.groupby(TARGET)[FEATURES].mean().T
    t["abs_standardised_diff"] = (t[1] - t[0]).abs() / df[FEATURES].std()
    Z = StandardScaler().fit_transform(df[FEATURES])
    nn = NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)[0][:, 1]
    try:
        leakage = check_group_leakage(data)
    except RuntimeError as e:
        leakage = {"checked": True, "error": str(e)}
    summary = {
        "near_duplicates_scaled_dist_lt_0.05": int((nn < 0.05).sum()),
        "nearest_neighbour_distance_quantiles": {str(q): float(np.quantile(nn, q)) for q in (0.01, 0.05, 0.5)},
        "group_leakage_check": leakage,
        "n_rows": len(df), "class_counts": df[TARGET].value_counts().to_dict(),
        "missing": int(df.isna().sum().sum()), "duplicates": int(df.duplicated().sum()),
        "n_pairs_abs_corr_gt_0.9": int((pairs.abs() > 0.9).sum()),
        "vif": dict(zip(FEATURES, map(float, vif))),
        "iqr_outlier_counts": outliers.to_dict(),
        "top_class_separating_features": t["abs_standardised_diff"].sort_values(ascending=False).head(10).to_dict(),
    }
    (out / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=int))
    plt.figure(figsize=(4, 3)); sns.countplot(x=df[TARGET].map({0: "benign", 1: "malignant"})); plt.tight_layout()
    plt.savefig(out / "class_distribution.png", dpi=120); plt.close()
    plt.figure(figsize=(11, 9)); sns.heatmap(corr, cmap="vlag", center=0, xticklabels=True, yticklabels=True)
    plt.tight_layout(); plt.savefig(out / "correlation_heatmap.png", dpi=110); plt.close()
    top = list(summary["top_class_separating_features"])[:6]
    fig, ax = plt.subplots(2, 3, figsize=(11, 6))
    for a, f in zip(ax.ravel(), top):
        sns.boxplot(data=df, x=TARGET, y=f, ax=a)
    plt.tight_layout(); plt.savefig(out / "top_features_by_class.png", dpi=110); plt.close()
    print(json.dumps({k: v for k, v in summary.items() if k not in ("vif", "iqr_outlier_counts")}, indent=2, default=int))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/wdbc.csv")
    ap.add_argument("--out", default="artifacts/eda")
    a = ap.parse_args()
    main(a.data, a.out)
