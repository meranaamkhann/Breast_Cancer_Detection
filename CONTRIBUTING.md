# Contributing
Keep ML logic in `ml/`, HTTP in `app/`, UI in `web/index.html` (single file, no build step). Never fit preprocessing outside a Pipeline; never tune on the test set;
never show a metric the pipeline did not produce; keep the research-only disclaimer wherever results appear. Run `pytest` and `python tests/e2e/ui_check.py` before a PR.
