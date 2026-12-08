import json
import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import cloudpickle
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from shap import TreeExplainer

from src.explainability.shap_explainer import explain, verify_output
from src.utils.config import ATOL, FEATURES, ROOT, RTOL, SHAP_CONFIG

EXPERIMENT = "cardiac-cleveland"
REGISTERED_NAME = "cardiac-cleveland-xgboost"
PAYLOADS = ("model", "explainer/tree_explainer.pkl", "shap/reference.npz")


def configure_tracking():
    directory = ROOT / "runtime"
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        directory.mkdir(exist_ok=True)
        uri = f"sqlite:///{directory / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(os.getenv("MLFLOW_REGISTRY_URI") or uri)
    return uri


def ensure_experiment(uri):
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None and uri.startswith("sqlite:///"):
        db = Path(uri.removeprefix("sqlite:///")).resolve()
        client.create_experiment(EXPERIMENT, artifact_location=(db.parent / "mlartifacts").as_uri())
    return mlflow.set_experiment(EXPERIMENT)


def digest(path):
    if path.is_file():
        return sha256(path.read_bytes()).hexdigest()
    files = {file.relative_to(path).as_posix(): digest(file) for file in sorted(path.rglob("*")) if file.is_file()}
    return sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def download(client, run_id, artifact, destination):
    return Path(client.download_artifacts(run_id, artifact, str(destination)))


@dataclass
class Bundle:
    model: object
    explainer: TreeExplainer
    manifest: dict
    reference: dict


def load_bundle(run_id=None, model_version=None):
    configure_tracking()
    client = MlflowClient()
    registered = None
    if model_version:
        registered = client.get_model_version(REGISTERED_NAME, model_version)
        if run_id and run_id != registered.run_id:
            raise ValueError("La version Registry et le run sélectionnent des modèles différents.")
        run_id = registered.run_id
    if not run_id:
        experiment = client.get_experiment_by_name(EXPERIMENT)
        runs = client.search_runs(
            [experiment.experiment_id], "attributes.status = 'FINISHED' AND tags.bundle_ready = 'true'",
            order_by=["attributes.start_time DESC"], max_results=1,
        ) if experiment else []
        if not runs:
            raise RuntimeError("Aucun bundle vérifié dans MLflow. Lancer l’entraînement.")
        run_id = runs[0].info.run_id
    with TemporaryDirectory() as temp:
        root = Path(temp)
        manifest = json.loads(download(client, run_id, "manifest.json", root).read_text())
        if (manifest["run_id"] != run_id or tuple(manifest["features"]) != FEATURES
                or manifest["shap"] != SHAP_CONFIG or set(manifest["digests"]) != set(PAYLOADS)):
            raise ValueError("Manifeste incompatible.")
        if registered and str(registered.version) != manifest["model_version"]:
            raise ValueError("La version Registry ne correspond pas au manifeste.")
        paths = {name: download(client, run_id, name, root) for name in PAYLOADS}
        for name, path in paths.items():
            if digest(path) != manifest["digests"][name]:
                raise ValueError(f"Empreinte différente pour {name}.")
        model = mlflow.xgboost.load_model(str(paths["model"]))
        with paths["explainer/tree_explainer.pkl"].open("rb") as stream:
            explainer = cloudpickle.load(stream)
        if not isinstance(explainer, TreeExplainer) or tuple(model.get_booster().feature_names) != FEATURES:
            raise ValueError("Modèle ou explainer incompatible.")
        with np.load(paths["shap/reference.npz"], allow_pickle=False) as archive:
            reference = dict(archive.items())
    probe = pd.DataFrame(reference["train_inputs"][:16], columns=FEATURES)
    values, base = explain(explainer, probe)
    np.testing.assert_allclose(values, reference["train_shap"][:16], atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(base, reference["base"], atol=ATOL, rtol=RTOL)
    verify_output(model, probe, values, base)
    return Bundle(model, explainer, manifest, reference)
