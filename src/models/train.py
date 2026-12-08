import argparse
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import cloudpickle
import mlflow
import mlflow.shap
import mlflow.xgboost
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.data.load_data import load_cleveland
from src.data.preprocessing import fit_imputation, split_data, transform
from src.explainability.shap_analysis import global_summary
from src.explainability.shap_explainer import create_explainer, explain, verify_output
from src.models.bundle import (
    PAYLOADS, REGISTERED_NAME, configure_tracking, digest, download, ensure_experiment, load_bundle,
)
from src.models.evaluate import evaluate
from src.utils.config import FEATURES, IMPUTATION, ROOT, SEED, SHAP_CONFIG, THRESHOLD, XGB_PARAMS


def train(threshold=THRESHOLD, register=True, report_root=ROOT / "reports/evaluation"):
    if not 0 < threshold < 1:
        raise ValueError("Le seuil doit être strictement compris entre 0 et 1.")
    np.random.seed(SEED)
    features, target, audit = load_cleveland()
    raw_train, raw_test, y_train, y_test = split_data(features, target)
    fill = fit_imputation(raw_train)
    x_train, x_test = transform(raw_train, fill), transform(raw_test, fill)
    model = XGBClassifier(**XGB_PARAMS).fit(x_train, y_train)
    explainer = create_explainer(model)
    values, base = explain(explainer, x_train)
    verify_output(model, x_train, values, base)
    verify_output(model, x_test, *explain(explainer, x_test))
    ref_positions, stable_positions = train_test_split(
        np.arange(len(x_train)), test_size=0.25, random_state=SEED, stratify=y_train,
    )
    uri = configure_tracking()
    ensure_experiment(uri)
    packages = (ROOT / "requirements.txt").read_text().splitlines()
    with TemporaryDirectory() as temp, mlflow.start_run() as run:
        root = Path(temp)
        run_id = run.info.run_id
        for name in ("evaluation", "explainer", "shap"):
            (root / name).mkdir()
        results = evaluate(y_test, model.predict_proba(x_test)[:, 1], threshold, root / "evaluation")
        rank = global_summary(values, root / "shap")
        np.savez_compressed(
            root / "shap/reference.npz", train_inputs=x_train.to_numpy(), train_shap=values,
            base=base, rank=np.asarray(rank), train_row_ids=x_train.index.to_numpy(),
            test_row_ids=x_test.index.to_numpy(), ref_positions=ref_positions,
            stable_positions=stable_positions,
        )
        (root / "evaluation/metrics.json").write_text(json.dumps(results, indent=2))
        with (root / "explainer/tree_explainer.pkl").open("wb") as stream:
            cloudpickle.dump(explainer, stream)
        audit.update({
            "train_indices": x_train.index.tolist(), "test_indices": x_test.index.tolist(),
            "train_class_counts": y_train.value_counts().to_dict(),
            "test_class_counts": y_test.value_counts().to_dict(),
        })
        mlflow.log_dict(audit, "data/dataset.json")
        mlflow.log_params({
            **XGB_PARAMS, "seed": SEED, "train_size": len(x_train), "test_size": len(x_test),
            "threshold": threshold, "imputation": json.dumps(IMPUTATION),
            "imputation_values": json.dumps(fill), **SHAP_CONFIG,
        })
        mlflow.log_metrics({key: value for key, value in results["metrics"].items() if value is not None})
        mlflow.xgboost.log_model(
            model, "model", model_format="ubj", pip_requirements=packages,
            signature=infer_signature(x_train, model.predict(x_train)),
        )
        for name in ("evaluation", "explainer", "shap"):
            mlflow.log_artifacts(str(root / name), name)

        def predict_margin(matrix):
            return model.predict(pd.DataFrame(matrix, columns=FEATURES), output_margin=True)

        # API officielle de logging. Le résultat KernelSHAP est un complément distinct.
        mlflow.shap.log_explanation(predict_margin, x_train.iloc[:8], artifact_path="mlflow_shap_kernel")
        client = MlflowClient()
        with TemporaryDirectory() as download_dir:
            hashes = {
                name: digest(download(client, run_id, name, Path(download_dir))) for name in PAYLOADS
            }
        manifest = {
            "run_id": run_id, "model_version": run_id, "explainer_version": run_id,
            "trained_at": datetime.now(timezone.utc).isoformat(), "features": list(FEATURES),
            "threshold": threshold, "seed": SEED, "fill": fill, "imputation": IMPUTATION,
            "shap": SHAP_CONFIG, "dataset_sha256": audit["sha256"], "dataset_source": audit["source"],
            "xgboost_params": XGB_PARAMS, "digests": hashes, "explainer_serializer": "cloudpickle",
            "python": platform.python_version(),
            "versions": {name: version(name) for name in (line.split("==")[0] for line in packages)},
        }
        mlflow.log_dict(manifest, "manifest.json")
        load_bundle(run_id)
        if register:
            entry = mlflow.register_model(f"runs:/{run_id}/model", REGISTERED_NAME)
            manifest.update(model_version=str(entry.version), model_name=REGISTERED_NAME)
            mlflow.log_dict(manifest, "manifest.json")
            load_bundle(model_version=str(entry.version))
            client.set_model_version_tag(REGISTERED_NAME, entry.version, "explainer_uri",
                                         f"runs:/{run_id}/explainer/tree_explainer.pkl")
        mlflow.set_tags({"bundle_ready": "true", "model_version": manifest["model_version"],
                         "explainer_version": run_id})
        copytree(root / "evaluation", report_root / run_id)
    return manifest, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--no-register", action="store_true", help="Backend sans Model Registry.")
    args = parser.parse_args()
    manifest, results = train(args.threshold, register=not args.no_register)
    print(json.dumps({"run_id": manifest["run_id"], "model_version": manifest["model_version"], **results}, indent=2))


if __name__ == "__main__":
    main()
