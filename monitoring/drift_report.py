"""Compare les SHAP de deux cohortes expliquées par un même bundle MLflow."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from scipy.stats import ks_2samp

from src.data.load_data import load_cleveland, validate_features
from src.data.preprocessing import transform
from src.explainability.shap_explainer import explain, verify_output
from src.models.bundle import load_bundle
from src.models.evaluate import evaluate, plt
from src.utils.config import ATOL, CATEGORIES, FEATURES, ROOT, RTOL, SEED


def psi_edges(reference, bins=10):
    values = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(values) == 1:
        value = values.item()
        return np.array([-np.inf, value, np.nextafter(value, np.inf), np.inf])
    return np.r_[-np.inf, values[1:-1], np.inf]


def population_stability_index(reference, current, bins=10, epsilon=1e-6):
    reference, current = np.asarray(reference), np.asarray(current)
    if (reference.ndim != 1 or current.ndim != 1 or not reference.size or not current.size
            or not np.isfinite(reference).all() or not np.isfinite(current).all()
            or bins < 2 or not 0 < epsilon < 1):
        raise ValueError("Le PSI requiert deux séries non vides et finies, au moins deux classes et un epsilon valide.")
    edges = psi_edges(reference, bins)
    distributions = []
    for sample in (reference, current):
        frequency = np.histogram(sample, bins=edges)[0] / sample.size
        frequency = np.maximum(frequency, epsilon)
        distributions.append(frequency / frequency.sum())
    ref, cur = distributions
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def holm(p_values):
    values = np.asarray(p_values)
    order = np.argsort(values, kind="stable")
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted


def drift_table(reference, current, moderate=0.10, high=0.25, alpha=0.05, bins=10):
    rows = []
    for name in reference:
        score = population_stability_index(reference[name], current[name], bins)
        ks = ks_2samp(reference[name], current[name], method="auto")
        rows.append({
            "feature": name, "psi": score, "ks_statistic": float(ks.statistic), "p_value": float(ks.pvalue),
            "drift_status": "high" if score >= high else ("moderate" if score >= moderate else "low"),
        })
    for row, adjusted in zip(rows, holm([row["p_value"] for row in rows]), strict=True):
        row["p_value_holm"] = float(adjusted)
        row["ks_significant"] = bool(adjusted < alpha)
        row["ks_interpretation"] = (
            "Différence détectée après correction de Holm." if row["ks_significant"]
            else "Évidence insuffisante après correction de Holm."
        )
    return sorted(rows, key=lambda row: -row["psi"])


def select_cohorts(bundle, scenario, current_csv=None):
    if scenario not in {"stable", "synthetic", "external"}:
        raise ValueError("Scénario inconnu.")
    reference = bundle.reference
    all_features, _, audit = load_cleveland()
    if audit["sha256"] != bundle.manifest["dataset_sha256"]:
        raise ValueError("La copie Cleveland diffère de la référence du run.")
    row_ids = reference["train_row_ids"]
    raw_reference = all_features.loc[row_ids[reference["ref_positions"]]]
    labels = None
    if scenario == "external":
        if current_csv is None:
            raise ValueError("Le scénario external exige --current-csv.")
        current = pd.read_csv(current_csv)
        if "target" in current:
            labels = current.pop("target")
            if not pd.api.types.is_numeric_dtype(labels) or not labels.isin([0, 1]).all():
                raise ValueError("La colonne target doit contenir uniquement des labels 0 ou 1.")
    else:
        current = all_features.loc[row_ids[reference["stable_positions"]]].copy()
        if scenario == "synthetic":
            rng = np.random.default_rng(SEED)
            changed = rng.random(len(current)) < 0.85
            current.loc[changed, ["cp", "thal", "exang"]] = [4, 7, 1]
            current["oldpeak"] = (current["oldpeak"] + 2).clip(upper=10)
    return raw_reference, validate_features(current), labels


def input_drift(reference, current, output):
    mapping = ColumnMapping(target=None, prediction=None,
                            categorical_features=list(CATEGORIES),
                            numerical_features=[name for name in FEATURES if name not in CATEGORIES])
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current, column_mapping=mapping)
    report.save_html(str(output / "evidently_input_drift.html"))
    (output / "evidently_input_drift.json").write_text(report.json())


def plot_distributions(reference, current, rows, output):
    fig, axes = plt.subplots(5, 3, figsize=(13, 13), layout="constrained")
    for ax, row in zip(axes.flat, rows):
        name = row["feature"]
        edges = np.histogram_bin_edges(np.r_[reference[name], current[name]], bins=12)
        for sample, label in ((reference, "Référence"), (current, "Actuel")):
            ax.hist(sample[name], bins=edges, weights=np.ones(len(sample)) / len(sample),
                    histtype="step", linewidth=1.5, label=label)
        ax.set_title(f"{name} · PSI {row['psi']:.3f}", color="firebrick" if row["drift_status"] == "high" else "black")
    for ax in axes.flat[len(rows):]:
        ax.remove()
    axes.flat[0].legend()
    fig.supxlabel("Contribution SHAP (log-odds)")
    fig.supylabel("Fréquence relative")
    fig.savefig(output / "shap_distributions.png", dpi=140)
    plt.close(fig)


def generate(bundle, scenario, output, current_csv=None, moderate=0.10, high=0.25, alpha=0.05, bins=10):
    if not 0 < moderate < high or not 0 < alpha < 1 or bins < 2:
        raise ValueError("Seuils de monitoring ou nombre d’intervalles invalides.")
    raw_ref, raw_cur, labels = select_cohorts(bundle, scenario, current_csv)
    if min(len(raw_ref), len(raw_cur)) < 2:
        raise ValueError("Deux observations par cohorte sont nécessaires au minimum.")
    fill = bundle.manifest["fill"]
    ref, cur = transform(raw_ref, fill), transform(raw_cur, fill)
    ref_values, ref_base = explain(bundle.explainer, ref)
    cur_values, cur_base = explain(bundle.explainer, cur)
    verify_output(bundle.model, ref, ref_values, ref_base)
    verify_output(bundle.model, cur, cur_values, cur_base)
    ref_positions = bundle.reference["ref_positions"]
    np.testing.assert_allclose(ref_values, bundle.reference["train_shap"][ref_positions], atol=ATOL, rtol=RTOL)
    ref_shap = pd.DataFrame(ref_values, columns=FEATURES)
    cur_shap = pd.DataFrame(cur_values, columns=FEATURES)
    rows = drift_table(ref_shap, cur_shap, moderate, high, alpha, bins)
    ref_prob, cur_prob = (bundle.model.predict_proba(frame)[:, 1] for frame in (ref, cur))
    prediction = drift_table(pd.DataFrame({"probability": ref_prob}), pd.DataFrame({"probability": cur_prob}),
                             moderate, high, alpha, bins)[0]
    threshold = bundle.manifest["threshold"]
    prediction.update(reference_positive_rate=float((ref_prob >= threshold).mean()),
                      current_positive_rate=float((cur_prob >= threshold).mean()))
    affected = [row["feature"] for row in rows if row["drift_status"] != "low" or row["ks_significant"]]
    report = {
        "monitored_at": datetime.now(timezone.utc).isoformat(),
        **{key: bundle.manifest[key] for key in ("model_version", "explainer_version", "run_id")},
        "scenario": scenario, "synthetic": scenario == "synthetic",
        "reference_count": len(ref), "current_count": len(cur),
        "thresholds": {"moderate_psi": moderate, "high_psi": high, "ks_alpha": alpha, "psi_bins": bins},
        "explanation_drift": rows, "most_affected_features": affected,
        "severity": rows[0]["drift_status"], "prediction_drift": prediction,
        "missing_rates": {"reference": raw_ref.isna().mean().to_dict(), "current": raw_cur.isna().mean().to_dict()},
        "performance": evaluate(labels, cur_prob, threshold) if labels is not None else None,
        "conclusion": (
            "Des signaux de dérive méritent une investigation des cohortes, du codage et des distributions "
            "d’entrée. Confirmer sur d’autres fenêtres et recueillir des labels avant de décider d’une mise à jour."
            if affected else "Aucun signal selon les seuils configurés. Continuer la surveillance par fenêtres."
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    input_drift(ref, cur, output)
    pd.DataFrame(rows).to_csv(output / "shap_drift.csv", index=False)
    plot_distributions(ref_shap, cur_shap, rows, output)
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("stable", "synthetic", "external"), required=True)
    parser.add_argument("--current-csv", type=Path)
    identity = parser.add_mutually_exclusive_group()
    identity.add_argument("--run-id")
    identity.add_argument("--model-version")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--moderate-psi", type=float, default=0.10)
    parser.add_argument("--high-psi", type=float, default=0.25)
    parser.add_argument("--ks-alpha", type=float, default=0.05)
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()
    if (args.scenario == "external") != (args.current_csv is not None):
        parser.error("--current-csv est requis uniquement pour le scénario external.")
    output = args.output or ROOT / "reports/monitoring" / (
        args.scenario + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    bundle = load_bundle(args.run_id, args.model_version)
    report = generate(bundle, args.scenario, output, args.current_csv,
                      args.moderate_psi, args.high_psi, args.ks_alpha, args.bins)
    print(json.dumps({"report": str(output / "report.json"), "severity": report["severity"],
                      "most_affected_features": report["most_affected_features"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
