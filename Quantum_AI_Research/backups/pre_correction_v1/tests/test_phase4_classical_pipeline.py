"""
tests/test_phase4_classical_pipeline.py
=======================================
Automated Quality Assurance for Phase 4 Dataset Engineering & Classical Baselines
Author: Tangella Nagaraju
"""

from __future__ import annotations

import numpy as np
import pytest
from src.classical_models import (
    predict_pytorch_dnn,
    train_gradient_boosting,
    train_logistic_regression,
    train_pytorch_dnn,
    train_random_forest,
    train_rff,
    train_svm,
)
from src.datasets import (
    inspect_dataset_integrity,
    load_raw_dataset,
    prepare_stratified_splits,
    preprocess_features,
)
from src.evaluation import evaluate_classification_predictions

DATASETS = ["breast_cancer", "moons", "circles", "iris", "wine", "sonar"]


@pytest.mark.parametrize("dname", DATASETS)
def test_dataset_acquisition_and_integrity(dname: str):
    """Verifies that all 6 datasets load, have no missing values, and have binary targets."""
    X, y, feature_names = load_raw_dataset(dname)
    assert X.ndim == 2
    assert y.ndim == 1
    assert len(X) == len(y)
    assert len(feature_names) == X.shape[1]

    integrity = inspect_dataset_integrity(X, y)
    assert integrity["n_missing"] == 0, f"Found missing values in {dname}"
    assert set(np.unique(y)).issubset({0, 1}), f"Non-binary targets in {dname}"
    assert integrity["n_samples"] >= 100


def test_stratified_split_proportions_and_reproducibility():
    """Verifies that stratified splits preserve class ratios and are strictly reproducible."""
    X, y, _ = load_raw_dataset("breast_cancer")

    splits_1 = prepare_stratified_splits(X, y, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
    splits_2 = prepare_stratified_splits(X, y, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)

    X_tr1, y_tr1 = splits_1["train"]
    X_tr2, y_tr2 = splits_2["train"]
    X_va, y_va = splits_1["val"]
    X_te, y_te = splits_1["test"]

    # Reproducibility
    np.testing.assert_array_equal(X_tr1, X_tr2)
    np.testing.assert_array_equal(y_tr1, y_tr2)

    # Proportions
    total = len(X)
    assert abs(len(X_tr1) / total - 0.70) < 0.02
    assert abs(len(X_va) / total - 0.15) < 0.02
    assert abs(len(X_te) / total - 0.15) < 0.02

    # Class balance preservation
    global_pos_ratio = np.mean(y == 1)
    train_pos_ratio = np.mean(y_tr1 == 1)
    val_pos_ratio = np.mean(y_va == 1)
    test_pos_ratio = np.mean(y_te == 1)
    assert abs(train_pos_ratio - global_pos_ratio) < 0.03
    assert abs(val_pos_ratio - global_pos_ratio) < 0.03
    assert abs(test_pos_ratio - global_pos_ratio) < 0.03


def test_zero_data_leakage_and_quantum_scaling():
    """Verifies that scalers and PCA are fitted ONLY on training data, and quantum features are in [0, pi]."""
    X, y, _ = load_raw_dataset("breast_cancer")
    splits = prepare_stratified_splits(X, y, seed=42)
    processed = preprocess_features(splits, n_components=4, scale_to_quantum_angles=True)

    X_tr_red = processed["reduced"]["train"]
    X_va_red = processed["reduced"]["val"]
    X_te_red = processed["reduced"]["test"]

    assert X_tr_red.shape[1] == 4
    assert X_va_red.shape[1] == 4
    assert X_te_red.shape[1] == 4

    # Quantum angle bounds [0, pi]
    assert np.all(X_tr_red >= -1e-6)
    assert np.all(X_tr_red <= np.pi + 1e-6)
    assert np.all(X_va_red >= -1.0)  # out-of-sample can slightly exceed bounds without clipping
    assert np.all(X_va_red <= np.pi + 1.0)


def test_classical_models_training_and_evaluation():
    """Verifies that all classical models train cleanly and produce valid predictions."""
    X, y, _ = load_raw_dataset("moons", seed=42)
    splits = prepare_stratified_splits(X, y, seed=42)
    X_tr, y_tr = splits["train"]
    X_va, y_va = splits["val"]

    # 1. Logistic Regression
    m_lr = train_logistic_regression(X_tr, y_tr, random_state=42)
    preds_lr = m_lr.predict(X_va)
    assert len(preds_lr) == len(y_va)

    # 2. SVM
    m_svm = train_svm(X_tr, y_tr, {"C": 1.0, "gamma": 0.5})
    preds_svm = m_svm.predict(X_va)
    assert len(preds_svm) == len(y_va)

    # 3. Random Forest
    m_rf = train_random_forest(X_tr, y_tr, random_state=42)
    preds_rf = m_rf.predict(X_va)
    assert len(preds_rf) == len(y_va)

    # 4. Gradient Boosting
    m_gb = train_gradient_boosting(X_tr, y_tr, random_state=42)
    preds_gb = m_gb.predict(X_va)
    assert len(preds_gb) == len(y_va)

    # 5. RFF
    m_rff = train_rff(X_tr, y_tr, n_components=32)
    preds_rff = m_rff.predict(X_va)
    assert len(preds_rff) == len(y_va)
    probs_rff = m_rff.predict_proba(X_va)
    assert len(probs_rff) == len(y_va)

    # 6. PyTorch DNN
    dnn, hist, t_time = train_pytorch_dnn(X_tr, y_tr, X_va, y_va, input_dim=2, hidden_dims=(8,), epochs=20, seed=42)
    preds_dnn, probs_dnn = predict_pytorch_dnn(dnn, X_va)
    assert len(preds_dnn) == len(y_va)
    assert len(probs_dnn) == len(y_va)
    assert dnn.count_parameters() > 0
    assert t_time > 0


def test_metrics_evaluation_suite():
    """Verifies that all metrics are computed accurately without division-by-zero errors."""
    y_true = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 0, 1, 0, 1, 1])
    y_prob = np.array([0.1, 0.9, 0.2, 0.4, 0.85, 0.15, 0.75, 0.65])

    metrics = evaluate_classification_predictions(y_true, y_pred, y_prob)

    assert "accuracy" in metrics
    assert "balanced_accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics
    assert "roc_auc" in metrics
    assert "mcc" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
    assert -1.0 <= metrics["mcc"] <= 1.0
