import pytest

from ml.data.acquire import from_sklearn


@pytest.fixture(scope="session")
def dataset_csv(tmp_path_factory):
    """Uses scikit-learn's bundled WDBC copy ONLY to exercise the code paths in tests.
    No metric from this fixture is ever reported as a project result."""
    d = tmp_path_factory.mktemp("data") / "processed"
    d.mkdir()
    path = d / "wdbc.csv"
    from_sklearn().to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def artifacts(dataset_csv, tmp_path_factory):
    from ml.training.train import run

    out = tmp_path_factory.mktemp("artifacts")
    run(dataset_csv, out, fast=True)
    return out
