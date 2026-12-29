"""Evaluation metrics. Prediction rule everywhere: positive iff p > 0.5
(ties are Negative), matching Keras BinaryAccuracy(threshold=0.5)."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)


def compute_metrics(y_true, p_positive) -> dict:
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(p_positive, dtype=float).ravel()
    assert y.shape == p.shape and len(y) > 0
    pred = (p > 0.5).astype(int)
    eps = 1e-7
    pc = np.clip(p, eps, 1 - eps)
    loss = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    prec, rec, f1, support = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0)
    macro = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float),
                        where=row_sums > 0)
    return {
        "n": int(len(y)), "accuracy": float(accuracy_score(y, pred)), "loss": loss,
        "precision_positive": float(prec[1]), "recall_positive": float(rec[1]),
        "f1_positive": float(f1[1]),
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]), "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "per_class": {
            "Negative": {"precision": float(prec[0]), "recall": float(rec[0]),
                         "f1": float(f1[0]), "support": int(support[0])},
            "Positive": {"precision": float(prec[1]), "recall": float(rec[1]),
                         "f1": float(f1[1]), "support": int(support[1])},
        },
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "confusion_matrix_row_normalized": [[float(cm_norm[0, 0]), float(cm_norm[0, 1])],
                                            [float(cm_norm[1, 0]), float(cm_norm[1, 1])]],
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
