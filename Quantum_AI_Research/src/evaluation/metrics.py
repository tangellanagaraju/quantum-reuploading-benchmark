"""
src/evaluation/metrics.py
=========================
Comprehensive Evaluation Metrics Suite for Scientific Benchmarking
Author: Tangella Nagaraju
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classification_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, float]:
    """Computes comprehensive binary classification metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))

    roc_auc = 0.5
    if y_prob is not None:
        try:
            # If 2D proba array (N, 2), take positive class
            if y_prob.ndim == 2 and y_prob.shape[1] == 2:
                prob_pos = y_prob[:, 1]
            else:
                prob_pos = y_prob.ravel()
            roc_auc = float(roc_auc_score(y_true, prob_pos))
        except Exception:
            roc_auc = float(bal_acc)
    else:
        roc_auc = float(bal_acc)

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "mcc": round(mcc, 4),
    }


def benchmark_model_execution(
    fit_fn: Callable[[], Any],
    predict_fn: Callable[[], tuple[np.ndarray, np.ndarray | None]],
    y_true: np.ndarray,
    n_params: int = 0,
) -> dict[str, Any]:
    """Measures training time, inference time, parameter count and classification metrics."""
    # Measure training time
    t0_train = time.perf_counter()
    _ = fit_fn()
    train_time = time.perf_counter() - t0_train

    # Measure inference time
    t0_infer = time.perf_counter()
    y_pred, y_prob = predict_fn()
    infer_time = time.perf_counter() - t0_infer

    metrics = evaluate_classification_predictions(y_true, y_pred, y_prob)
    metrics["train_time_s"] = round(train_time, 4)
    metrics["infer_time_s"] = round(infer_time, 4)
    metrics["n_params"] = n_params
    cm = confusion_matrix(y_true, y_pred).tolist()
    metrics["confusion_matrix"] = cm

    return metrics
