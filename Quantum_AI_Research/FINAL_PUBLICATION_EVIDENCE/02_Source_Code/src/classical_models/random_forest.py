"""
src/classical_models/random_forest.py
======================================
Random Forest Baseline
Author: Tangella Nagaraju
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: int | None = 5,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Fits Random Forest baseline."""
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)
    return clf


def count_random_forest_nodes(model: RandomForestClassifier) -> int:
    """Returns total node count across all trees in the ensemble."""
    return sum(tree.tree_.node_count for tree in model.estimators_)
