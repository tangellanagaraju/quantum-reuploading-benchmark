"""
tests/test_classical_baselines.py
===================================
Phase 9 — Classical Baseline Tests

Tests verify:
1. MLP builds and counts parameters correctly
2. MLP parameter count matches quantum circuit target
3. MLP forward pass produces correct output shape
4. SVM tunes without error (smoke test, 3 trials)
5. RFF pipeline tunes and trains without error (smoke test)
6. evaluate() returns valid metric dict
7. compute_metrics() returns all required keys
8. train_mlp() returns a dict with required keys
9. MLP predictions are in valid class range
10. Results CSV is created after full run (integration smoke test)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from classical_models.mlp import MLP, build_matched_mlp
from classical_models.rff_baseline import train_rff, tune_rff
from classical_models.svm_baseline import train_svm, tune_svm
from preprocessing.data_loader import load_processed
from training.trainer import compute_metrics, evaluate, train_mlp

SEED = 42
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)

# Small synthetic dataset for fast tests
N_TRAIN, N_VAL, N_FEAT = 60, 20, 4
X_train_s = rng.uniform(0, np.pi, (N_TRAIN, N_FEAT)).astype(np.float64)
y_train_s = rng.integers(0, 2, N_TRAIN)
X_val_s = rng.uniform(0, np.pi, (N_VAL, N_FEAT)).astype(np.float64)
y_val_s = rng.integers(0, 2, N_VAL)


# ---------------------------------------------------------------------------
# Test 1 — MLP builds with correct architecture
# ---------------------------------------------------------------------------


def test_mlp_builds():
    model = MLP(input_dim=4, hidden_dim=8, n_classes=2)
    assert isinstance(model, MLP)
    assert model.count_parameters() > 0


# ---------------------------------------------------------------------------
# Test 2 — Parameter matching
# ---------------------------------------------------------------------------


def test_matched_mlp_params():
    """build_matched_mlp should produce a model with ~n_qubits*n_layers params."""
    model = build_matched_mlp(input_dim=4, n_classes=2, n_qubits=4, n_layers=3)
    n_params = model.count_parameters()
    target = 4 * 3  # 12
    # The matched MLP may have slightly more params due to rounding; allow 5×
    assert n_params >= 1, f"MLP has 0 params: {n_params}"
    assert n_params <= target * 5, f"MLP params {n_params} >> target {target}"


# ---------------------------------------------------------------------------
# Test 3 — MLP forward pass shape
# ---------------------------------------------------------------------------


def test_mlp_forward_shape():
    model = MLP(input_dim=4, hidden_dim=8, n_classes=2)
    x = torch.tensor(X_train_s[:8], dtype=torch.float32)
    out = model(x)
    assert out.shape == (8, 2), f"Expected (8,2), got {out.shape}"


# ---------------------------------------------------------------------------
# Test 4 — train_mlp returns required keys
# ---------------------------------------------------------------------------


def test_train_mlp_returns_keys():
    model = MLP(input_dim=4, hidden_dim=4, n_classes=2)
    result = train_mlp(model, X_train_s, y_train_s, X_val_s, y_val_s, epochs=10, patience=5)
    required = {"model", "train_losses", "val_losses", "best_val_acc", "epochs_run", "train_time_seconds"}
    for key in required:
        assert key in result, f"Missing key: {key}"


# ---------------------------------------------------------------------------
# Test 5 — compute_metrics returns all required keys
# ---------------------------------------------------------------------------


def test_compute_metrics_keys():
    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    metrics = compute_metrics(y_true, y_pred, average="binary")
    for key in ("accuracy", "f1", "precision", "recall"):
        assert key in metrics, f"Missing metric: {key}"
        assert 0.0 <= metrics[key] <= 1.0, f"Metric {key} out of range: {metrics[key]}"


# ---------------------------------------------------------------------------
# Test 6 — evaluate() works on sklearn-API objects
# ---------------------------------------------------------------------------


def test_evaluate_on_svm():
    svm_tune = tune_svm(X_train_s, y_train_s, n_trials=3)
    model = train_svm(X_train_s, y_train_s, svm_tune["best_params"])
    metrics = evaluate(model, X_val_s, y_val_s, average="binary")
    assert "accuracy" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0


# ---------------------------------------------------------------------------
# Test 7 — SVM tune produces valid best_params
# ---------------------------------------------------------------------------


def test_svm_tune_params():
    result = tune_svm(X_train_s, y_train_s, n_trials=3)
    assert "best_params" in result
    assert "C" in result["best_params"]
    assert "gamma" in result["best_params"]
    assert result["best_params"]["C"] > 0
    assert result["best_params"]["gamma"] > 0


# ---------------------------------------------------------------------------
# Test 8 — RFF pipeline trains and evaluates
# ---------------------------------------------------------------------------


def test_rff_trains():
    rff_result = tune_rff(X_train_s, y_train_s, n_components=10, n_trials=3)
    model = train_rff(X_train_s, y_train_s, rff_result["best_params"], n_components=10)
    preds = model.predict(X_val_s)
    assert preds.shape == (N_VAL,), f"Expected shape ({N_VAL},), got {preds.shape}"
    assert set(preds).issubset({0, 1}), f"Unexpected classes: {set(preds)}"


# ---------------------------------------------------------------------------
# Test 9 — MLP predictions are in valid class range
# ---------------------------------------------------------------------------


def test_mlp_predictions_valid_range():
    model = MLP(input_dim=4, hidden_dim=4, n_classes=2)
    result = train_mlp(model, X_train_s, y_train_s, X_val_s, y_val_s, epochs=5, patience=3)
    trained_model = result["model"]
    trained_model.eval()
    with torch.no_grad():
        x = torch.tensor(X_val_s, dtype=torch.float32)
        preds = trained_model(x).argmax(dim=1).numpy()
    assert set(preds).issubset({0, 1}), f"Unexpected predictions: {set(preds)}"


# ---------------------------------------------------------------------------
# Test 10 — Results CSV exists (integration: data processed earlier)
# ---------------------------------------------------------------------------


def test_dataset_summary_csv_exists():
    csv_path = Path(__file__).resolve().parents[1] / "results" / "tables" / "dataset_summary.csv"
    assert csv_path.exists(), f"dataset_summary.csv not found at {csv_path}"


# ---------------------------------------------------------------------------
# Test 11 — Processed data is loadable for all datasets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["iris", "breast_cancer", "moons", "circles", "digits"])
def test_load_processed_datasets(name):
    X, y = load_processed(name, "train")
    assert X.shape[0] > 0, f"{name}: empty training set"
    assert y.shape[0] == X.shape[0], f"{name}: X/y length mismatch"
    assert X.min() >= -1e-6, f"{name}: X below 0"
    assert X.max() <= np.pi + 1e-4, f"{name}: X above pi"
