import numpy as np
import shap
from scipy.special import expit

from src.utils.config import ATOL, FEATURES, RTOL, SHAP_CONFIG


def create_explainer(model):
    return shap.TreeExplainer(model, **SHAP_CONFIG)


def explain(explainer, frame):
    # SHAP 0.46 / XGBoost binary:logistic produit une marge unique de classe 1.
    values = np.asarray(explainer.shap_values(frame, check_additivity=True), dtype=float)
    base = np.asarray(explainer.expected_value, dtype=float)
    if values.shape != (len(frame), len(FEATURES)) or base.size != 1:
        raise ValueError("Format SHAP inattendu pour la sortie binaire XGBoost.")
    if not np.isfinite(values).all() or not np.isfinite(base).all():
        raise ValueError("Contributions SHAP non finies.")
    return values, float(base.item())


def verify_output(model, frame, values, base):
    if list(model.classes_) != [0, 1] or model.get_xgb_params()["objective"] != "binary:logistic":
        raise ValueError("Le modèle doit expliquer la marge de la classe positive.")
    reconstructed = base + values.sum(axis=1)
    np.testing.assert_allclose(reconstructed, model.predict(frame, output_margin=True), atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(expit(reconstructed), model.predict_proba(frame)[:, 1], atol=ATOL, rtol=RTOL)
