"""
src/classical_models/rff_baseline.py
======================================
Random Fourier Features (RFF) Linear Classifier
-------------------------------------------------

Scientific rationale
--------------------
Random Fourier Features (Rahimi & Recht 2007) approximate an RBF kernel
in a finite-dimensional feature space.  A linear classifier on top of RFF
features is a natural classical analogue to quantum feature maps — both
project input data into a high-dimensional space and apply a linear
classifier.  This baseline isolates how much of the quantum model's power
comes from the kernel approximation vs. genuine quantum effects.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42


def _rff_objective(
    trial: optuna.Trial,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_components: int,
) -> float:
    """Optuna objective: 5-fold CV accuracy of RFF pipeline."""
    gamma = trial.suggest_float("gamma", 1e-3, 10.0, log=True)
    C = trial.suggest_float("C", 1e-2, 1e3, log=True)

    pipe = Pipeline([
        ("rff", RBFSampler(gamma=gamma, n_components=n_components, random_state=SEED)),
        ("clf", LogisticRegression(C=C, max_iter=500, random_state=SEED)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    return float(scores.mean())


def tune_rff(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_components: int = 50,
    n_trials: int = 20,
) -> dict[str, Any]:
    """Run Optuna search for RFF classifier.

    Parameters
    ----------
    X_train : ndarray, shape (N, F)
    y_train : ndarray, shape (N,)
    n_components : int — RFF output dimensionality (like qubit Hilbert space dim)
    n_trials : int

    Returns
    -------
    dict with keys: best_params, best_cv_accuracy, study
    """
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(
        lambda trial: _rff_objective(trial, X_train, y_train, n_components),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    return {
        "best_params": study.best_params,
        "best_cv_accuracy": study.best_value,
        "study": study,
    }


class RFFBaseline:
    """Random Fourier Features Linear Classifier."""

    def __init__(self, n_components: int = 50, gamma: float = 1.0, C: float = 1.0) -> None:
        self.n_components = n_components
        self.gamma = gamma
        self.C = C
        self.pipe = Pipeline([
            ("rff", RBFSampler(gamma=gamma, n_components=n_components, random_state=SEED)),
            ("clf", LogisticRegression(C=C, max_iter=500, random_state=SEED)),
        ])

    def fit(self, X: np.ndarray, y: np.ndarray) -> RFFBaseline:
        self.pipe.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.pipe.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipe.predict_proba(X)

    def count_parameters(self) -> int:
        clf = self.pipe.named_steps["clf"]
        return int(clf.coef_.size + clf.intercept_.size)


def count_rff_params(model: Any) -> int:
    """Returns number of trainable parameters in RFF linear classifier."""
    if hasattr(model, "count_parameters"):
        return model.count_parameters()
    elif hasattr(model, "named_steps"):
        clf = model.named_steps["clf"]
        return int(clf.coef_.size + clf.intercept_.size)
    return 0


def train_rff(
    X_train: np.ndarray,
    y_train: np.ndarray,
    best_params: dict[str, float] | None = None,
    n_components: int = 50,
    gamma: float = 0.5,
    alpha: float = 1.0,
) -> RFFBaseline:
    """Fit RFF pipeline with hyperparameters on training set."""
    g = best_params["gamma"] if best_params and "gamma" in best_params else gamma
    c = best_params["C"] if best_params and "C" in best_params else (1.0 / max(alpha, 1e-4))
    model = RFFBaseline(n_components=n_components, gamma=g, C=c)
    model.fit(X_train, y_train)
    return model
