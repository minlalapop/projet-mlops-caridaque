import numpy as np
import pandas as pd

from src.models.evaluate import plt
from src.utils.config import FEATURES, RANK_ATOL


def global_order(importances):
    """Tri décroissant avec groupes d'ex æquo à distance <= RANK_ATOL du maximum du groupe."""
    pending = sorted(range(len(FEATURES)), key=lambda index: -importances[index])
    ordered = []
    while pending:
        anchor = importances[pending[0]]
        tied = [index for index in pending if anchor - importances[index] <= RANK_ATOL]
        ordered.extend(sorted(tied))
        pending = pending[len(tied):]
    return ordered


def global_summary(values, output):
    frame = pd.DataFrame(values, columns=FEATURES)
    mean_abs = frame.abs().mean()
    summary = pd.DataFrame({
        "mean_abs_shap": mean_abs, "mean_shap": frame.mean(), "std_shap": frame.std(ddof=0),
        "q05": frame.quantile(0.05), "median": frame.median(), "q95": frame.quantile(0.95),
    }).iloc[global_order(mean_abs.to_numpy())]
    summary.to_csv(output / "global_importance.csv", index_label="feature")
    ax = summary["mean_abs_shap"].iloc[::-1].plot.barh(figsize=(8, 5))
    ax.set_xlabel("Moyenne des |SHAP| (log-odds)")
    ax.figure.savefig(output / "global_importance.png", dpi=150, bbox_inches="tight")
    plt.close(ax.figure)
    return list(summary.index)


def top_factors(values):
    indices = np.argsort(-np.abs(values), kind="stable")[:3]
    return [
        {
            "feature": FEATURES[index], "shap_value": float(values[index]),
            "impact": "increases_risk" if values[index] > 0 else (
                "decreases_risk" if values[index] < 0 else "neutral"
            ),
        }
        for index in indices
    ]
