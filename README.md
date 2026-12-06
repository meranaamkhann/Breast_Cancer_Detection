# CellSight — breast cancer detection lab (research demo)

> This application is an educational and research prototype. It has not been validated for clinical use and must not be used to diagnose, rule out, or make treatment decisions about breast cancer. Results require interpretation by qualified healthcare professionals.

Slide the 30 cell-nucleus measurements (Wisconsin Diagnostic Breast Cancer data) and watch a calibrated ML model respond live — with an animated probability gauge,
a radar profile, a conformal prediction set, input-quality warnings and a plain-language "why this output?" built from Shapley values.

![detect](docs/screenshots/3_malignant_example.png)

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
| `python run.py --full --retrain` | retrain with the full 9-model comparison (slower, a few minutes) |
| `python run.py --port 8001` | different port |
| `python run.py --strict-data` | fail instead of using the labelled fallback data copy |

If the official UCI download is blocked, the app uses scikit-learn's bundled copy of WDBC and **says so** in the footer and on the Model tab.

## What you get
- **Detect** — sliders + exact-entry boxes (ranges and starting points come from the training data), real held-out benign/malignant examples, live gauge, radar, conformal set, flags, Shapley "why".
- **Insights** — what separates the classes, permutation importance, measurement guide.
- **Model** — sensitivity/specificity/ROC-AUC/Brier with bootstrap CIs, ROC/PR/calibration curves, confusion matrix, interactive threshold explorer, model comparison, trust & limits.
Every number shown is produced by the training pipeline (`artifacts/evaluation.json`); nothing is hard-coded.

![model](docs/screenshots/5_model.png)

## How it's built (and why you can trust the evaluation)
Stratified 80/20 split with the test set used once · scaling inside every pipeline fold · nested CV for model choice · calibration (none/Platt/isotonic) and the decision
threshold chosen from cross-validated training predictions with tuning inside each fold · conformal prediction sets · bootstrap CIs · identifier-leakage guard.
Details: [docs/METHODOLOGY.md](docs/METHODOLOGY.md), [docs/DATASET.md](docs/DATASET.md), [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Tests
```bash
pytest -q                          # 19 ML tests + 5 server tests
pip install playwright && playwright install chromium
python tests/e2e/ui_check.py       # real browser, first-run path, sliders, tabs, mobile, console errors
```

## Limitations (please read)
One small historical dataset (569 samples); **no independent external validation was performed** (tooling exists: `ml/evaluation/external_validate.py`); possible demographic
bias and distribution shift; conformal guarantees are approximate and void under shift; input warnings are heuristics. A "benign" output never rules out cancer and a
"malignant" output never confirms it. Clinical use would need prospective multi-site validation and regulatory review — not done, not claimed.

Screenshots above were captured from an automated test run in an offline sandbox, so they use the bundled data copy; yours will show whichever source your machine used.
