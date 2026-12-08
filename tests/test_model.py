import numpy as np

from src.data.load_data import load_cleveland
from src.data.preprocessing import fit_imputation, split_data, transform
from src.explainability.shap_analysis import top_factors
from src.utils.config import FEATURES


def test_source_and_binary_stratified_split():
    features, target, audit = load_cleveland()
    train, test, y_train, y_test = split_data(features, target)
    assert features.shape == (303, 13)
    assert audit["missing"]["ca"] == 4 and audit["missing"]["thal"] == 2
    assert target.value_counts().to_dict() == {0: 164, 1: 139}
    assert set(train.index).isdisjoint(test.index)
    assert (len(train), len(test)) == (242, 61)
    assert abs(y_train.mean() - y_test.mean()) < 0.02
    fill = fit_imputation(train)
    assert fill["ca"] == train["ca"].mode().iat[0]
    assert fill["thal"] == train["thal"].mode().iat[0]
    assert transform(test, fill).notna().all().all()


def test_model_uses_train_only_and_reports_test_metrics(bundle, trained_run):
    features, target, _ = load_cleveland()
    train, test, _, _ = split_data(features, target)
    assert bundle.manifest["fill"] == fit_imputation(train)
    np.testing.assert_array_equal(bundle.reference["test_row_ids"], test.index)
    results = trained_run[1]
    assert np.asarray(results["confusion_matrix"]).sum() == len(test)
    assert all(0 <= value <= 1 for value in results["metrics"].values())


def test_signed_top_three():
    values = np.zeros(13)
    values[[0, 1, 2, 4]] = [2, -4, 1, 2]
    factors = top_factors(values)
    assert [(row["feature"], row["shap_value"], row["impact"]) for row in factors] == [
        (FEATURES[1], -4, "decreases_risk"), (FEATURES[0], 2, "increases_risk"),
        (FEATURES[4], 2, "increases_risk"),
    ]
