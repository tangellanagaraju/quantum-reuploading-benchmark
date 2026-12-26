"""
src/classical_models/v3_2_pipelines.py
======================================
Protocol v3.2 Classical Baselines with Strict Fold-Local Preprocessing Pipelines
and Train-Only Hyperparameter Optimization.

Resolves Phase 13E classical fairness findings cleanly:
1. Fits `StandardScaler`, optional `PCA(n_components=n_qubits)`, and `MinMaxScaler((0, pi))`
   STRICTLY inside `sklearn.pipeline.Pipeline` during inner 5-fold StratifiedKFold CV.
2. Uses comparable Optuna TPE tuning budgets (20 trials x 5-fold CV inside X_train)
   for `SVM_RBF`, `Tuned_RFF`, `LogisticRegression`, and `RandomForest`.
3. Never accesses held-out test labels unless explicitly passed an unlocked evaluation slice.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import optuna
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

optuna.logging.set_verbosity(optuna.logging.WARNING)


def build_preprocessing_steps(
    reduce_to_qubits: int | None,
    raw_dim: int,
    scale_to_quantum_angles: bool = True,
) -> list[tuple[str, Any]]:
    """Construct fold-local preprocessing transformers for sklearn Pipeline."""
    steps: list[tuple[str, Any]] = [("scaler_std", StandardScaler())]
    if reduce_to_qubits is not None and raw_dim > reduce_to_qubits:
        steps.append(("pca", PCA(n_components=reduce_to_qubits, random_state=42)))
    if scale_to_quantum_angles:
        steps.append(("scaler_angles", MinMaxScaler(feature_range=(0.0, float(np.pi)))))
    return steps


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = 0.5
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "roc_auc": auc,
    }


def run_v3_2_classical_suite(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_eval_raw: np.ndarray,
    y_eval: np.ndarray,
    n_qubits: int,
    seed: int = 42,
    n_trials: int = 20,
    n_cv_folds: int = 5,
    feature_mode: str = "Reduced_Features",
) -> list[dict[str, Any]]:
    """
    Train and evaluate all 7 Protocol v3.2 classical baselines using strict fold-local
    `Pipeline` preprocessing and comparable train-only Optuna hyperparameter search.
    """
    raw_dim = int(X_train_raw.shape[1])
    reduce_dims = n_qubits if feature_mode == "Reduced_Features" else None
    prep_steps = build_preprocessing_steps(reduce_dims, raw_dim, scale_to_quantum_angles=True)
    effective_dim = min(raw_dim, n_qubits) if reduce_dims is not None else raw_dim
    cv = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=seed)

    results: list[dict[str, Any]] = []

    def _fit_and_eval(model_name: str, pipe: Pipeline, n_params: int, budget_desc: str, cv_score: float, best_hp: dict[str, Any], search_time_s: float) -> None:
        t0 = time.perf_counter()
        pipe.fit(X_train_raw, y_train)
        fit_t = (time.perf_counter() - t0) + search_time_s
        t1 = time.perf_counter()
        y_pred = pipe.predict(X_eval_raw)
        if hasattr(pipe, "predict_proba"):
            y_prob = pipe.predict_proba(X_eval_raw)[:, 1]
        else:
            dec = pipe.decision_function(X_eval_raw)
            y_prob = 1.0 / (1.0 + np.exp(-np.clip(dec, -20.0, 20.0)))
        inf_t = time.perf_counter() - t1
        m = _compute_metrics(y_eval, y_pred, y_prob)
        results.append({
            "model": model_name,
            "feature_space": feature_mode,
            "trainable_parameters": n_params,
            "tuning_budget": budget_desc,
            "cv_macro_f1": float(cv_score),
            "best_params": str(best_hp),
            "train_time_s": float(fit_t),
            "infer_time_s": float(inf_t),
            **{f"eval_{k}": v for k, v in m.items()},
        })

    # 1. DummyMajority
    _fit_and_eval(
        "DummyMajority",
        Pipeline(prep_steps + [("clf", DummyClassifier(strategy="most_frequent"))]),
        0,
        "Untuned (0 trials)",
        np.nan,
        {},
        0.0,
    )

    # 2. LogisticRegression (Optuna C, fold-local Pipeline, 20 trials)
    t_s = time.perf_counter()
    def _obj_lr(trial: optuna.Trial) -> float:
        c = trial.suggest_float("C", 1e-3, 100.0, log=True)
        pipe = Pipeline(prep_steps + [("clf", LogisticRegression(C=c, max_iter=1000, random_state=seed))])
        return float(np.mean(cross_val_score(pipe, X_train_raw, y_train, cv=cv, scoring="f1_macro")))

    st_lr = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st_lr.optimize(_obj_lr, n_trials=n_trials)
    _fit_and_eval(
        "LogisticRegression",
        Pipeline(prep_steps + [("clf", LogisticRegression(C=st_lr.best_params["C"], max_iter=1000, random_state=seed))]),
        effective_dim + 1,
        f"Optuna {n_trials} trials x {n_cv_folds}-fold Pipeline CV",
        st_lr.best_value,
        st_lr.best_params,
        time.perf_counter() - t_s,
    )

    # 3. SVM_RBF (Optuna C & gamma, fold-local Pipeline, 20 trials)
    t_s = time.perf_counter()
    def _obj_svm(trial: optuna.Trial) -> float:
        c = trial.suggest_float("C", 1e-2, 1e3, log=True)
        g = trial.suggest_categorical("gamma", ["scale", "auto", 0.01, 0.1, 1.0, 5.0])
        pipe = Pipeline(prep_steps + [("clf", SVC(C=c, kernel="rbf", gamma=g, random_state=seed))])
        return float(np.mean(cross_val_score(pipe, X_train_raw, y_train, cv=cv, scoring="f1_macro")))

    st_svm = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st_svm.optimize(_obj_svm, n_trials=n_trials)
    _fit_and_eval(
        "SVM_RBF",
        Pipeline(prep_steps + [("clf", SVC(C=st_svm.best_params["C"], kernel="rbf", gamma=st_svm.best_params["gamma"], probability=True, random_state=seed))]),
        -1,
        f"Optuna {n_trials} trials x {n_cv_folds}-fold Pipeline CV",
        st_svm.best_value,
        st_svm.best_params,
        time.perf_counter() - t_s,
    )

    # 4. Tuned_RFF (Optuna gamma & C, RBFSampler(50)+LogReg inside fold-local Pipeline, 20 trials)
    t_s = time.perf_counter()
    def _obj_rff(trial: optuna.Trial) -> float:
        g = trial.suggest_float("gamma", 1e-3, 10.0, log=True)
        c = trial.suggest_float("C", 1e-3, 100.0, log=True)
        pipe = Pipeline(prep_steps + [
            ("rff", RBFSampler(gamma=g, n_components=50, random_state=seed)),
            ("clf", LogisticRegression(C=c, max_iter=1000, random_state=seed)),
        ])
        return float(np.mean(cross_val_score(pipe, X_train_raw, y_train, cv=cv, scoring="f1_macro")))

    st_rff = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st_rff.optimize(_obj_rff, n_trials=n_trials)
    _fit_and_eval(
        "Tuned_RFF",
        Pipeline(prep_steps + [
            ("rff", RBFSampler(gamma=st_rff.best_params["gamma"], n_components=50, random_state=seed)),
            ("clf", LogisticRegression(C=st_rff.best_params["C"], max_iter=1000, random_state=seed)),
        ]),
        51,
        f"Optuna {n_trials} trials x {n_cv_folds}-fold Pipeline CV",
        st_rff.best_value,
        st_rff.best_params,
        time.perf_counter() - t_s,
    )

    # 5. RandomForest (Optuna n_estimators & max_depth, fold-local Pipeline, 20 trials)
    t_s = time.perf_counter()
    def _obj_rf(trial: optuna.Trial) -> float:
        ne = trial.suggest_int("n_estimators", 50, 250, step=50)
        md = trial.suggest_int("max_depth", 2, 12)
        pipe = Pipeline(prep_steps + [("clf", RandomForestClassifier(n_estimators=ne, max_depth=md, random_state=seed))])
        return float(np.mean(cross_val_score(pipe, X_train_raw, y_train, cv=cv, scoring="f1_macro")))

    st_rf = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st_rf.optimize(_obj_rf, n_trials=n_trials)
    _fit_and_eval(
        "RandomForest",
        Pipeline(prep_steps + [("clf", RandomForestClassifier(n_estimators=st_rf.best_params["n_estimators"], max_depth=st_rf.best_params["max_depth"], random_state=seed))]),
        -1,
        f"Optuna {n_trials} trials x {n_cv_folds}-fold Pipeline CV",
        st_rf.best_value,
        st_rf.best_params,
        time.perf_counter() - t_s,
    )

    # 6. CompactMLP (fixed compact capacity hidden=(6,))
    _fit_and_eval(
        "CompactMLP",
        Pipeline(prep_steps + [("clf", MLPClassifier(hidden_layer_sizes=(6,), max_iter=300, random_state=seed, early_stopping=False))]),
        (effective_dim * 6 + 6) + (6 + 1),
        "Fixed architecture hidden=(6,), 300 max iter",
        np.nan,
        {"hidden_layer_sizes": (6,)},
        0.0,
    )

    # 7. StandardMLP (fixed wider MLP hidden=(32,))
    _fit_and_eval(
        "StandardMLP",
        Pipeline(prep_steps + [("clf", MLPClassifier(hidden_layer_sizes=(32,), max_iter=300, random_state=seed, early_stopping=False))]),
        (effective_dim * 32 + 32) + (32 + 1),
        "Fixed architecture hidden=(32,), 300 max iter",
        np.nan,
        {"hidden_layer_sizes": (32,)},
        0.0,
    )

    return results
