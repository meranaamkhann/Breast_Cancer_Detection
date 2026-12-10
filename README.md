# CellSight: a breast cytology workbench (research demo)

> This application is an educational and research prototype. It has not been validated for clinical use and must not be used to diagnose, rule out, or make treatment decisions about breast cancer. Results require interpretation by qualified healthcare professionals.

Move 30 cell-nucleus measurements (Wisconsin Diagnostic Breast Cancer data) and watch a calibrated model respond live. Every measurement is a ruler drawn over where
benign and malignant cases actually fall in the training data, so you can see *why* a value matters, not just what the model says.

![workbench](docs/screenshots/workbench.png)

## Run it (one command)
```bash
# Windows: double-click start.bat        macOS/Linux: ./start.sh
# or manually:
pip install -r requirements.txt
python run.py
```
Your browser opens at http://127.0.0.1:8000. **First run only:** it downloads the dataset, trains the model (about a minute — the page shows live progress), then starts.
Later runs start instantly. Needs Python 3.10+ and nothing else (no Node, no database, no second terminal).

| Command | What it does |
|---|---|
| `python run.py` | start (trains first time) |
| `python run.py --full --retrain` | retrain with the full model comparison (8 candidates, plus XGBoost and LightGBM if installed) (slower, a few minutes) |
| `python run.py --port 8001` | different port |
| `python run.py --strict-data` | fail instead of using the labelled fallback data copy |

If the official UCI download is blocked, the app uses scikit-learn's bundled copy of WDBC and **says so** in the footer and on the Model tab.

## Troubleshooting
- **numpy / scikit-learn "incompatible with cpython-313" or "cp312" errors** → your `.venv` mixes Python versions. Run `fix-env.bat` (Windows) or `./fix-env.sh`, or delete `.venv` and recreate it once. Never run `python -m venv .venv` inside an activated environment.
- **Port busy** → `python run.py --port 8001`.
- **Anything else** → the launcher prints the real error; send it with `python --version`.

## What you can do
- **Workbench**: distribution rulers with exact-entry boxes, real held-out benign and malignant examples, a live estimate on a 0-100% line with the decision cutoff,
  conformal "plausible classes", input-quality notes, a radar profile, Shapley-style "what pushed the output", and a **what-if curve** that shows where changing one
  measurement would carry the model across its cutoff. Copy or paste all values as JSON. Save cases. Print a one-page report (or save it as PDF from the print dialog).
- **Cases**: saved in your browser only; rename, reopen, and **compare any two** side by side (overlaid radar, biggest differences).
- **Batch**: upload a CSV (up to 500 rows; names like `radius_mean`, `mean radius`, `radius error` all work). Bad rows are listed, never repaired. Add a `diagnosis` (M/B) or
  `malignant` (1/0) column to get an agreement table with your own labels. Download results as CSV.
- **Insights**: which measurements separate the groups, a distribution explorer for any of the 30, permutation importance, a measurement guide.
- **Model**: sensitivity, specificity, ROC-AUC and Brier with bootstrap intervals, ROC / precision-recall / calibration curves, confusion matrix, an interactive threshold explorer,
  the model comparison, and what is and is not validated. Light and dark themes.

Every number shown is produced by the training pipeline (`artifacts/evaluation.json`); nothing is hard-coded. When the model is right at its cutoff the app says it is "on the fence".

![model](docs/screenshots/model.png)

## Research mode and paper workflow
```bash
python -m research.run_all --quick      # a few minutes: check everything works
python -m research.run_all              # full pre-declared protocol (10-40 min)
python -m paper.make_paper --build-pdf  # manuscript draft + tables + figures from the real results (needs pandoc + LaTeX for the PDF)
```
The Research tab shows the same results in the app. See [docs/RESEARCH.md](docs/RESEARCH.md) for what each analysis answers and [docs/PUBLISHING_CHECKLIST.md](docs/PUBLISHING_CHECKLIST.md) for what the code
cannot do for you: **run on the official data, obtain independent external validation, state a defensible contribution, and write the literature review.** No acceptance by any venue can be promised.

## Using it beyond your own laptop
Default is local only (127.0.0.1). For a lab network: `python run.py --host 0.0.0.0 --api-key YOUR_KEY` behind an HTTPS reverse proxy, or `docker compose up --build`
(Docker files are provided but were not built in the authoring environment). Models are checksum-verified on load, requests are size- and rate-limited, nothing identifying is stored server-side
(saved cases stay in the browser). See [SECURITY.md](SECURITY.md). Do not enter real patient data without a privacy and ethics review.

## How it's built (and why you can trust the evaluation)
Stratified 80/20 split with the test set used once · scaling inside every pipeline fold · nested CV for model choice · calibration (none/Platt/isotonic) and the decision
threshold chosen from cross-validated training predictions with tuning inside each fold · conformal prediction sets · bootstrap CIs · identifier-leakage guard.
Details: [docs/METHODOLOGY.md](docs/METHODOLOGY.md), [docs/DATASET.md](docs/DATASET.md), [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Tests
```bash
pytest -q                          # 19 ML + 8 server + 11 research/paper tests
pip install playwright && playwright install chromium
python tests/e2e/ui_check.py       # real browser, first-run path, sliders, tabs, mobile, console errors
```

## Cite
See `CITATION.cff` (replace the placeholder author before publishing). Licence: MIT, with a research-prototype / not-a-medical-device notice.

## Limitations (please read)
One small historical dataset (569 samples); **no independent external validation was performed** (tooling exists: `ml/evaluation/external_validate.py`); possible demographic
bias and distribution shift; conformal guarantees are approximate and void under shift; input warnings are heuristics. A "benign" output never rules out cancer and a
"malignant" output never confirms it. Clinical use would need prospective multi-site validation and regulatory review — not done, not claimed.

Screenshots above were captured from an automated test run in an offline sandbox, so they use the bundled data copy; yours will show whichever source your machine used.
