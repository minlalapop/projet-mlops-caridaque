import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from scipy.special import expit

from src.explainability.shap_analysis import global_order
from src.explainability.shap_explainer import explain
from src.models import bundle as artifacts
from src.utils.config import ATOL, FEATURES, RANK_ATOL, RTOL


@pytest.fixture(scope="module")
def reloaded(bundle):
    return artifacts.load_bundle(model_version=bundle.manifest["model_version"])


def test_reloaded_shap_values(reloaded):
    reference = reloaded.reference
    frame = pd.DataFrame(reference["train_inputs"], columns=FEATURES)
    values, base = explain(reloaded.explainer, frame)
    np.testing.assert_allclose(values, reference["train_shap"], atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(base, reference["base"], atol=ATOL, rtol=RTOL)


def test_global_shap_ranking(reloaded, tmp_path):
    reference = reloaded.reference
    frame = pd.DataFrame(reference["train_inputs"], columns=FEATURES)
    values, _ = explain(reloaded.explainer, frame)
    means = np.abs(values).mean(axis=0)
    client = MlflowClient()
    csv = client.download_artifacts(reloaded.manifest["run_id"], "shap/global_importance.csv", str(tmp_path))
    summary = pd.read_csv(csv).set_index("feature")
    np.testing.assert_allclose(means, summary.loc[list(FEATURES), "mean_abs_shap"], atol=ATOL, rtol=RTOL)
    actual = [FEATURES[index] for index in global_order(means)]
    assert actual == reference["rank"].tolist() == summary.index.tolist()
    # Résultat observé sur la copie Cleveland et la configuration versionnées.
    assert actual[:3] == ["thal", "ca", "cp"]


def test_global_shap_ties_follow_feature_order():
    means = np.zeros(len(FEATURES))
    means[:4] = [1, 1 + RANK_ATOL / 2, 0.5, 0.6]
    assert global_order(means)[:4] == [0, 1, 3, 2]


def test_positive_margin_additivity(reloaded):
    frame = pd.DataFrame(reloaded.reference["train_inputs"], columns=FEATURES)
    values, base = explain(reloaded.explainer, frame)
    margin = base + values.sum(axis=1)
    np.testing.assert_allclose(margin, reloaded.model.predict(frame, output_margin=True), atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(expit(margin), reloaded.model.predict_proba(frame)[:, 1], atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("artifact", ["model", "explainer/tree_explainer.pkl"])
def test_modified_artifact_is_rejected(bundle, monkeypatch, artifact):
    original = artifacts.download

    def corrupt(client, run_id, name, destination):
        path = original(client, run_id, name, destination)
        if name == artifact:
            if path.is_dir():
                (path / "unexpected").write_bytes(b"modified model")
            else:
                path.write_bytes(b"modified explainer")
        return path

    monkeypatch.setattr(artifacts, "download", corrupt)
    with pytest.raises(ValueError, match="Empreinte différente"):
        artifacts.load_bundle(bundle.manifest["run_id"])


def test_missing_explainer_is_rejected(bundle, monkeypatch):
    original = artifacts.download

    def missing(client, run_id, name, destination):
        if name == "explainer/tree_explainer.pkl":
            raise FileNotFoundError(name)
        return original(client, run_id, name, destination)

    monkeypatch.setattr(artifacts, "download", missing)
    with pytest.raises(FileNotFoundError, match="tree_explainer"):
        artifacts.load_bundle(bundle.manifest["run_id"])
