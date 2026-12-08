import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as api
from src.data.preprocessing import transform
from src.explainability.shap_analysis import top_factors
from src.explainability.shap_explainer import explain
from src.utils.config import FEATURES


@pytest.fixture
def client(trained_run, monkeypatch):
    monkeypatch.setenv("CARDIAC_RUN_ID", trained_run[0]["run_id"])
    monkeypatch.delenv("CARDIAC_MODEL_VERSION", raising=False)
    with TestClient(api.app) as client:
        yield client


def test_health_and_dynamic_prediction(client, patient, bundle):
    ready = client.get("/health")
    assert ready.status_code == 200
    assert ready.json()["run_id"] == bundle.manifest["run_id"]
    for candidate in (patient, {**patient, "oldpeak": 3.4, "thal": 7, "cp": 4}):
        response = client.post("/predict", json=candidate)
        assert response.status_code == 200
        result = response.json()
        frame = transform(pd.DataFrame([candidate], columns=FEATURES, dtype=float), bundle.manifest["fill"])
        expected_probability = bundle.model.predict_proba(frame)[0, 1]
        np.testing.assert_allclose(result["risk_probability"], expected_probability)
        assert result["prediction"] == int(expected_probability >= bundle.manifest["threshold"])
        expected_values, _ = explain(bundle.explainer, frame)
        assert result["top_factors"] == top_factors(expected_values[0])
        assert result["explainer_version"] == bundle.manifest["explainer_version"]
        assert result["disclaimer"] == api.DISCLAIMER


@pytest.mark.parametrize("column,value", [("age", "55"), ("ca", 5), ("sex", True), ("oldpeak", -1), ("extra", 1)])
def test_invalid_requests(client, patient, column, value):
    assert client.post("/predict", json={**patient, column: value}).status_code == 422


def test_missing_and_nonfinite(client, patient):
    patient.pop("ca")
    assert client.post("/predict", json=patient).status_code == 422
    invalid = client.post("/predict", content='{"oldpeak":NaN}', headers={"Content-Type": "application/json"})
    assert invalid.status_code == 422
    assert "NaN" not in invalid.text


def test_bundle_unavailable(trained_run, monkeypatch, patient):
    monkeypatch.setenv("CARDIAC_RUN_ID", "missing")
    monkeypatch.delenv("CARDIAC_MODEL_VERSION", raising=False)
    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json=patient).status_code == 503


def test_shap_failure(client, patient, monkeypatch):
    def fail(*args):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(api, "explain", fail)
    response = client.post("/predict", json=patient)
    assert response.status_code == 500
    assert "unexpected" not in response.text
