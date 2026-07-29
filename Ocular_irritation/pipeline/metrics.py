"""
Metrics
===============
"""

import traceback

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score


def calculate_metrics(y_true, y_pred, y_prob=None):
    """
    Calculate all classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (optional, for ROC-AUC and PR-AUC)

    Returns:
        Dictionary of metrics
    """
    # Confusion matrix
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        # Calculate metrics
        sensitivity = recall_score(y_true, y_pred, zero_division=0)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        gmean = np.sqrt(sensitivity * specificity)

        metrics = {
            "ROC_AUC": roc_auc_score(y_true, y_prob) if y_prob is not None else 0.0,
            "PR_AUC": average_precision_score(y_true, y_prob) if y_prob is not None else 0.0,
            "Accuracy": accuracy_score(y_true, y_pred),
            "Sensitivity": sensitivity,
            "Specificity": specificity,
            "GMean": gmean,
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "F1": f1_score(y_true, y_pred, zero_division=0),
            "MCC": matthews_corrcoef(y_true, y_pred),
            "Kappa": cohen_kappa_score(y_true, y_pred),
        }
    except Exception as e:
        print(f"Failed to calculate the metrics: {e}", flush=True)
        traceback.print_exc()
        metrics = {}

    return metrics
