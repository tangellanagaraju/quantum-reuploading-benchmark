"""
src/classical_models/gradient_boosting.py
=========================================
Gradient Boosting Baseline
Author: Tangella Nagaraju
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier


def train_gradient_boosting(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 3,
    random_state: int = 42,
) -> GradientBoostingClassifier:
    """Fits Gradient Boosting classifier."""
    clf = GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)
    return clf


def count_gradient_boosting_nodes(model: GradientBoostingClassifier) -> int:
    """Returns total tree node count."""
    return sum(stage[0].tree_.node_count for stage in model.estimators_)
