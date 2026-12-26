"""
src/classical_models/logistic_regression.py
============================================
Logistic Regression Baseline with Regularization
Author: Tangella Nagaraju
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    C: float = 1.0,
    penalty: str = "l2",
    max_iter: int = 500,
    random_state: int = 42,
) -> LogisticRegression:
    """Fits L2-regularized Logistic Regression baseline."""
    clf = LogisticRegression(
        C=C,
        penalty=penalty,
        solver="lbfgs",
        max_iter=max_iter,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)
    return clf


def count_logistic_regression_params(model: LogisticRegression) -> int:
    """Returns number of trainable parameters (weights + bias)."""
    return int(model.coef_.size + model.intercept_.size)
