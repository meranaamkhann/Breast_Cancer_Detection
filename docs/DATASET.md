# Dataset: Wisconsin Diagnostic Breast Cancer (WDBC)

- **Source:** UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- **Authors:** W. H. Wolberg, W. N. Street, O. L. Mangasarian (1993; donated 1995).
- **License:** listed on the UCI page as CC BY 4.0 - confirm there before redistributing.
- **Size:** 569 rows, 30 numeric features, 357 benign / 212 malignant (asserted by `ml/data/acquire.py`).
- **Acquisition:** `python -m ml.data.acquire` downloads `wdbc.data` to `data/raw/` (never modified), writes `data/processed/wdbc.csv`
  (named columns, `malignant`=1 for M), `data/processed/groups.csv` (sample ids) and `data/raw/PROVENANCE.json`
  (URL, UTC time, SHA-256, schema / missing / duplicate / class checks).
- **Fallback:** `--allow-sklearn-fallback` uses scikit-learn's bundled copy and records that in PROVENANCE.json (and therefore in
  `/api/v1/model/info`). It is never used silently, and ids are unavailable in that mode so identifier leakage cannot be checked.

## Features (10 base measurements x {mean, se, worst})
radius, texture, perimeter, area, smoothness, compactness, concavity, concave_points, symmetry, fractal_dimension; `se` = standard error
across nuclei in the image, `worst` = mean of the three largest values. Definitions: `ml/features.py`.

## Leakage checks
EDA reports exact/near duplicates (nearest-neighbour distance in standardised space) and training refuses to run if sample ids repeat
(`check_group_leakage`), because row-wise CV would then leak across folds. Whether several rows can come from one patient is **not documented**
by the source, so patient-level independence is assumed, not proven.

## Limitations
Small, historical, single-source data; demographics undocumented; features tied to one imaging/segmentation pipeline; highly collinear features.

## Independent external validation - status
**Not performed.** The author's tooling had no internet access, so candidate datasets were **not** live-researched or downloaded. From general knowledge
(unverified here), the commonly cited breast-cancer tabular sets are structurally incompatible with WDBC's 30 features: the original Wisconsin Breast Cancer (WBC)
set uses 9 ordinal cytology scores, Breast Cancer Coimbra uses blood/anthropometric markers, WPBC has a prognostic (recurrence) target,
and image sets such as BreakHis require re-extracting features with a different pipeline. **Do not pool or force-fit them.**
A random split of WDBC is not external validation.

Machinery for the real thing exists: `python -m ml.evaluation.external_validate --csv site.csv --source "Site, year, scanner" --independent-confirmed` runs `ml/evaluation/external_validate.py`, which
refuses (a) mismatched schemas, (b) any row identical to a training row, (c) runs without `--independent-confirmed`; it evaluates the saved model at
the saved threshold (no re-tuning), reports bootstrap CIs, conformal coverage and the OOD-flag rate, and writes `artifacts/external_validation.json`,
which the Performance page then displays. Until that file exists the app says no external validation was performed.
