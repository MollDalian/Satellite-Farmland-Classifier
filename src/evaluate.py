"""Metrics and plots used for every model."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)

from .data import CLASSES, ROOT


def evaluate(name, y_true, y_prob):
    """Print the metrics, save the plots to images/ and return the metrics."""
    y_pred = (np.asarray(y_prob) > 0.5).astype(int)
    scores = {"accuracy": accuracy_score(y_true, y_pred),
              "precision": precision_score(y_true, y_pred),
              "recall": recall_score(y_true, y_pred),
              "f1": f1_score(y_true, y_pred),
              "roc_auc": roc_auc_score(y_true, y_prob)}
    print(name, " | ".join(f"{key} {value:.4f}" for key, value in scores.items()))

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=CLASSES,
                                            ax=left, colorbar=False)
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=right)
    fig.suptitle(name)
    fig.tight_layout()
    (ROOT / "images").mkdir(exist_ok=True)
    fig.savefig(ROOT / "images" / f"{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.show()
    return scores
