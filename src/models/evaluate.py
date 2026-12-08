import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, accuracy_score,
    average_precision_score, confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score,
)


def evaluate(target, probability, threshold, output=None):
    predicted = np.asarray(probability) >= threshold
    matrix = confusion_matrix(target, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    both_classes = len(np.unique(target)) == 2
    metrics = {
        "accuracy": accuracy_score(target, predicted),
        "precision": precision_score(target, predicted, zero_division=0),
        "recall": recall_score(target, predicted, zero_division=0),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1": f1_score(target, predicted, zero_division=0),
        "roc_auc": roc_auc_score(target, probability) if both_classes else None,
        "average_precision": average_precision_score(target, probability) if both_classes else None,
    }
    if output is not None:
        figures = {"confusion_matrix": ConfusionMatrixDisplay(matrix).plot()}
        if both_classes:
            figures["roc"] = RocCurveDisplay.from_predictions(target, probability)
            figures["precision_recall"] = PrecisionRecallDisplay.from_predictions(target, probability)
        for name, display in figures.items():
            display.figure_.savefig(output / f"{name}.png", dpi=150, bbox_inches="tight")
            plt.close(display.figure_)
    return {"metrics": metrics, "confusion_matrix": matrix.tolist(), "threshold": threshold}
