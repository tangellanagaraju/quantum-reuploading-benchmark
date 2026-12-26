"""
tests/test_quantum_models.py
=============================
Phase 10–11 — QML Baseline and Adaptive Model Tests

Tests:
1. VQC circuit produces output in [-1, 1]
2. VQC predict returns valid binary labels
3. DRQ circuit produces output in [-1, 1]
4. DRQ predict returns valid binary labels
5. Adaptive model selects correct depth based on noise level
6. Adaptive use_entanglement logic
7. estimate_noise_level returns values in [0,1]
8. train_vqc returns required keys (smoke test, 3 epochs)
9. train_drq returns required keys (smoke test, 3 epochs)
10. train_adaptive_drq returns required keys (smoke test, 3 epochs)
11. Adaptive model uses fewer layers under high noise vs low noise
12. AdaptiveDRQ n_params is correct formula
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


from adaptive_circuits.noise_aware_drq import (
    estimate_noise_level,
    select_depth,
    train_adaptive_drq,
    use_entanglement,
)
from quantum_models.data_reuploading import (
    build_drq_device,
    drq_circuit,
    predict_drq,
    train_drq,
)
from quantum_models.vqc_basic import (
    build_vqc_device,
    predict_vqc,
    train_vqc,
    vqc_circuit,
)

SEED = 42
rng = np.random.default_rng(SEED)
N_QUBITS = 2  # keep small for fast tests
N_LAYERS = 2

# Tiny dataset for smoke tests
N_TR, N_VA = 12, 6
X_tr = rng.uniform(0, np.pi, (N_TR, N_QUBITS))
y_tr = rng.integers(0, 2, N_TR)
X_va = rng.uniform(0, np.pi, (N_VA, N_QUBITS))
y_va = rng.integers(0, 2, N_VA)


# ---------------------------------------------------------------------------
# Test 1 — VQC circuit output range
# ---------------------------------------------------------------------------


def test_vqc_circuit_range():
    dev = build_vqc_device(N_QUBITS)
    weights = rng.uniform(-np.pi, np.pi, (N_LAYERS, N_QUBITS))
    x = rng.uniform(0, np.pi, N_QUBITS)
    out = vqc_circuit(x, weights, N_QUBITS, N_LAYERS, dev)
    assert -1.0 - 1e-6 <= out <= 1.0 + 1e-6, f"VQC output {out} out of [-1,1]"


# ---------------------------------------------------------------------------
# Test 2 — VQC predict returns valid labels
# ---------------------------------------------------------------------------


def test_vqc_predict_labels():
    dev = build_vqc_device(N_QUBITS)
    weights = rng.uniform(-np.pi, np.pi, (N_LAYERS, N_QUBITS))
    preds = predict_vqc(X_va, weights, N_QUBITS, N_LAYERS, dev)
    assert preds.shape == (N_VA,)
    assert set(preds).issubset({0, 1}), f"Unexpected labels: {set(preds)}"


# ---------------------------------------------------------------------------
# Test 3 — DRQ circuit output range
# ---------------------------------------------------------------------------


def test_drq_circuit_range():
    dev = build_drq_device(N_QUBITS)
    weights = rng.uniform(-np.pi, np.pi, (N_LAYERS, N_QUBITS, 3))
    x = rng.uniform(0, np.pi, N_QUBITS)
    out = drq_circuit(x, weights, N_QUBITS, N_LAYERS, dev)
    assert -1.0 - 1e-6 <= out <= 1.0 + 1e-6, f"DRQ output {out} out of [-1,1]"


# ---------------------------------------------------------------------------
# Test 4 — DRQ predict returns valid labels
# ---------------------------------------------------------------------------


def test_drq_predict_labels():
    dev = build_drq_device(N_QUBITS)
    weights = rng.uniform(-np.pi, np.pi, (N_LAYERS, N_QUBITS, 3))
    preds = predict_drq(X_va, weights, N_QUBITS, N_LAYERS, dev)
    assert preds.shape == (N_VA,)
    assert set(preds).issubset({0, 1}), f"Unexpected labels: {set(preds)}"


# ---------------------------------------------------------------------------
# Test 5 — Adaptive depth selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("p_eff,expected_depth", [
    (0.001, 4),
    (0.005, 4),
    (0.007, 3),
    (0.010, 3),
    (0.020, 2),
    (0.030, 2),
    (0.050, 1),
    (0.100, 1),
])
def test_select_depth(p_eff, expected_depth):
    assert select_depth(p_eff) == expected_depth, (
        f"p_eff={p_eff}: expected depth {expected_depth}, got {select_depth(p_eff)}"
    )


# ---------------------------------------------------------------------------
# Test 6 — use_entanglement logic
# ---------------------------------------------------------------------------


def test_use_entanglement():
    assert use_entanglement(0.0) is True
    assert use_entanglement(0.01) is True
    assert use_entanglement(0.030) is True
    assert use_entanglement(0.031) is False
    assert use_entanglement(0.10) is False


# ---------------------------------------------------------------------------
# Test 7 — estimate_noise_level
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model,p,expected", [
    ("none", 0.0, 0.0),
    ("depolarizing", 0.01, 0.01),
    ("bit_flip", 0.01, 0.008),
    ("amplitude_damping", 0.01, 0.006),
])
def test_estimate_noise_level(model, p, expected):
    result = estimate_noise_level(2, model, p)
    assert abs(result - expected) < 1e-6, f"{model} p={p}: got {result}, expected {expected}"


# ---------------------------------------------------------------------------
# Test 8 — train_vqc smoke test (3 epochs)
# ---------------------------------------------------------------------------


def test_train_vqc_keys():
    res = train_vqc(X_tr, y_tr, X_va, y_va, n_qubits=N_QUBITS, n_layers=N_LAYERS,
                    epochs=3, patience=2)
    for key in ("weights", "train_losses", "val_losses", "best_val_acc",
                "epochs_run", "train_time_seconds", "n_params", "circuit_depth_approx"):
        assert key in res, f"Missing key: {key}"
    assert res["n_params"] == N_LAYERS * N_QUBITS


# ---------------------------------------------------------------------------
# Test 9 — train_drq smoke test (3 epochs)
# ---------------------------------------------------------------------------


def test_train_drq_keys():
    res = train_drq(X_tr, y_tr, X_va, y_va, n_qubits=N_QUBITS, n_layers=N_LAYERS,
                    epochs=3, patience=2)
    for key in ("weights", "train_losses", "best_val_acc", "n_params"):
        assert key in res, f"Missing key: {key}"
    assert res["n_params"] == N_LAYERS * N_QUBITS * 3


# ---------------------------------------------------------------------------
# Test 10 — train_adaptive_drq smoke test (3 epochs)
# ---------------------------------------------------------------------------


def test_train_adaptive_drq_keys():
    res = train_adaptive_drq(X_tr, y_tr, X_va, y_va, n_qubits=N_QUBITS,
                             noise_model="none", p_noise=0.0,
                             epochs=3, patience=2)
    for key in ("theta", "meas_weights", "k_scale", "n_layers", "p_eff",
                "best_val_acc", "n_params", "circuit_depth_approx"):
        assert key in res, f"Missing key: {key}"


# ---------------------------------------------------------------------------
# Test 11 — Adaptive uses fewer layers under high noise
# ---------------------------------------------------------------------------


def test_adaptive_fewer_layers_high_noise():
    low = select_depth(0.001)   # → 4
    high = select_depth(0.05)   # → 1
    assert high < low, f"High noise should give fewer layers: {high} vs {low}"


# ---------------------------------------------------------------------------
# Test 12 — AdaptiveDRQ n_params formula
# ---------------------------------------------------------------------------


def test_adaptive_n_params_formula():
    res = train_adaptive_drq(X_tr, y_tr, X_va, y_va, n_qubits=N_QUBITS,
                             noise_model="none", p_noise=0.0,
                             epochs=2, patience=2)
    # n_params = n_layers * n_qubits * 3 + n_qubits + 1
    expected = res["n_layers"] * N_QUBITS * 3 + N_QUBITS + 1
    assert res["n_params"] == expected, (
        f"n_params mismatch: got {res['n_params']}, expected {expected}"
    )
