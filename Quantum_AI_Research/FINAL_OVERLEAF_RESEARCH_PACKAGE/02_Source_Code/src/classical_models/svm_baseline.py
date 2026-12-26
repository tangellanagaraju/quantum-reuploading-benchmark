"""
src/classical_models/svm_baseline.py
======================================
RBF-SVM Baseline with Optuna Hyperparameter Tuning
---------------------------------------------------

Scientific rationale
--------------------
Support Vector Machines with RBF kernels are among the best-performing
classical models on small-to-medium tabular datasets — the same regime
where quantum advantage is claimed.  Using an untuned SVM would be
scientifically unfair.  We use Optuna to tune C and gamma over 20 trials
with cross-validation on the training split only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42


def _objective(
    trial: optuna.Trial,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> float:
    """Optuna objective: 5-fold CV accuracy on training set."""
    C = trial.suggest_float("C", 1e-2, 1e3, log=True)
    gamma = trial.suggest_float("gamma", 1e-4, 1e1, log=True)
    clf = SVC(C=C, gamma=gamma, kernel="rbf", random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="accuracy")
    return float(scores.mean())


def tune_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 20,
) -> dict[str, Any]:
    """Run Optuna hyperparameter search for RBF-SVM.

    Parameters
    ----------
    X_train : ndarray, shape (N, F) — training features in [0, π]
    y_train : ndarray, shape (N,)
    n_trials : int — number of Optuna trials

    Returns
    -------
    dict with keys: best_params, best_cv_accuracy, study
    """
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(
        lambda trial: _objective(trial, X_train, y_train),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    return {
        "best_params": study.best_params,
        "best_cv_accuracy": study.best_value,
        "study": study,
    }


def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    best_params: dict[str, float],
) -> SVC:
    """Fit SVM with best hyperparameters on the full training set."""
    clf = SVC(
        C=best_params["C"],
        gamma=best_params["gamma"],
        kernel="rbf",
        random_state=SEED,
    )
    clf.fit(X_train, y_train)
    return clf


def count_svm_params(clf: SVC, input_dim: int = 4) -> int:
    """Returns number of parameters (support vectors * feature dimension) stored in SVM."""
    if hasattr(clf, "support_vectors_"):
        return int(len(clf.support_vectors_) * clf.support_vectors_.shape[1])
    return 0
