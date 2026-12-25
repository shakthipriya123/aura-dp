"""
Clinical evaluation module for breast cancer detection models.
Surfaces Recall (Sensitivity) prominently: in oncological screening, false negatives
(missed malignant tumors) carry far higher clinical penalty than false positives.
"""

from typing import Any, Dict
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray, y_pred_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Computes standard and clinical performance metrics.
    1 = Malignant (positive class)
    0 = Benign (negative class)
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred_prob = np.asarray(y_pred_prob, dtype=np.float64)
    y_pred = (y_pred_prob >= threshold).astype(np.int32)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    try:
        # If all true labels are the same class in test split, roc_auc_score raises ValueError
        if len(np.unique(y_true)) > 1:
            auc = float(roc_auc_score(y_true, y_pred_prob))
        else:
            auc = 0.5
    except Exception:
        auc = 0.5

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # cm layout: [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    # Specificity = TN / (TN + FP)
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": round(acc, 4),
        "recall": round(rec, 4),            # PROMINENT CLINICAL METRIC (Sensitivity)
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "auc": round(auc, 4),
        "specificity": round(specificity, 4),
        "confusion_matrix": {
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,           # Critical: Missed Cancers
            "true_positive": tp,
        },
        "clinical_note": (
            f"Sensitivity (Recall): {rec*100:.1f}%. Missed malignant tumors: {fn} out of {fn + tp} cases."
        ),
    }
