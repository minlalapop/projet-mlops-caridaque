import pytest

from src.models.bundle import load_bundle
from src.models.train import train


@pytest.fixture(scope="session")
def trained_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("tracking")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{root / 'test.db'}")
        patch.delenv("MLFLOW_REGISTRY_URI", raising=False)
        manifest, results = train(report_root=root / "evaluation")
        yield manifest, results


@pytest.fixture(scope="session")
def bundle(trained_run):
    return load_bundle(trained_run[0]["run_id"])


@pytest.fixture
def patient():
    return {
        "age": 55, "sex": 0, "cp": 2, "trestbps": 125, "chol": 205, "fbs": 0,
        "restecg": 0, "thalach": 150, "exang": 0, "oldpeak": 0.8,
        "slope": 1, "ca": None, "thal": 3,
    }
