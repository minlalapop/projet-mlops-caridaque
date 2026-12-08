import json

import numpy as np
import pytest

from monitoring.drift_report import generate, holm, population_stability_index, select_cohorts


def test_psi_reference_bins_and_extremes():
    reference = np.arange(1, 101)
    assert population_stability_index(reference, reference) == pytest.approx(0)
    assert population_stability_index(reference, reference + 100) > 0.25
    assert population_stability_index(np.ones(12), np.zeros(12)) > 0.25
    assert population_stability_index(np.ones(12), np.ones(24)) == pytest.approx(0)
    with pytest.raises(ValueError):
        population_stability_index(reference, [np.nan])


def test_holm_preserves_feature_order():
    np.testing.assert_allclose(holm([0.04, 0.001, 0.02]), [0.04, 0.003, 0.04])


def test_controlled_shift_and_evidently(bundle, tmp_path):
    stable = generate(bundle, "stable", tmp_path / "stable")
    shifted = generate(bundle, "synthetic", tmp_path / "shifted")
    assert shifted["synthetic"] and not stable["synthetic"]
    assert stable["performance"] is None and shifted["performance"] is None
    assert stable["reference_count"] == shifted["reference_count"] == 181
    assert stable["current_count"] == shifted["current_count"] == 61
    assert shifted["severity"] == "high"
    assert shifted["explanation_drift"][0]["psi"] > stable["explanation_drift"][0]["psi"]
    affected = {row["feature"] for row in shifted["explanation_drift"] if row["ks_significant"]}
    assert {"oldpeak", "cp", "thal", "exang"} <= affected
    assert not any(row["ks_significant"] for row in stable["explanation_drift"])
    reference, current, _ = select_cohorts(bundle, "stable")
    assert set(reference.index).isdisjoint(current.index)
    assert set(bundle.reference["test_row_ids"]).isdisjoint(reference.index.union(current.index))
    output = tmp_path / "shifted"
    assert (output / "evidently_input_drift.html").stat().st_size > 1000
    assert len(json.loads((output / "evidently_input_drift.json").read_text())["metrics"]) >= 2
    assert (output / "shap_drift.csv").exists()
    assert (output / "shap_distributions.png").exists()


def test_external_labels_are_optional_and_evaluated(bundle, tmp_path):
    _, current, _ = select_cohorts(bundle, "stable")
    current["target"] = np.arange(len(current)) % 2
    csv = tmp_path / "public_demo.csv"
    current.to_csv(csv, index=False)
    report = generate(bundle, "external", tmp_path / "external", csv)
    assert np.asarray(report["performance"]["confusion_matrix"]).sum() == len(current)
    assert report["performance"]["metrics"]["roc_auc"] is not None
