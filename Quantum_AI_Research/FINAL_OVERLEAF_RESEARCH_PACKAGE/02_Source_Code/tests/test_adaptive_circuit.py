"""tests/test_adaptive_circuit.py
==============================
Unit tests for NoiseAwareAdaptiveDRQ (NA-ADR-HQNN) Model and Execution.
"""

import numpy as np
from src.adaptive_circuits.adaptive_qnn import (
    NoiseAwareAdaptiveDRQ,
    get_adaptive_circuit_profile,
)


def test_circuit_profile_calculation():
    # 4 qubits, depth 2, linear entanglement
    profile = get_adaptive_circuit_profile(n_qubits=4, depth=2, entanglement="linear")
    assert profile["n_qubits"] == 4
    assert profile["depth"] == 2
    assert profile["cnot_gates"] == 6
    assert profile["rotation_gates"] == 24
    assert profile["total_gates"] == 30
    assert profile["circuit_depth"] == 11  # Exact ASAP DAG depth (1 + 5*L for 4q linear)
    assert profile["trainable_parameters"] == 29  # 24 weights + 4 meas_weights + 1 bias


def test_adaptive_drq_initialization():
    # Low noise: depth 4, linear entanglement
    model_low = NoiseAwareAdaptiveDRQ(n_qubits=4, noise_rate=0.001)
    assert model_low.depth == 4
    assert model_low.entanglement == "linear"
    assert model_low.alpha > 0.99

    # High noise: depth 1, pruned CNOTs (entanglement='none')
    model_high = NoiseAwareAdaptiveDRQ(n_qubits=4, noise_rate=0.030)
    assert model_high.depth == 1
    assert model_high.entanglement == "none"
    assert model_high.resources["cnot_gates"] == 0


def test_adaptive_drq_forward_and_probabilities():
    model = NoiseAwareAdaptiveDRQ(n_qubits=2, depth=1, noise_rate=0.0, seed=42)
    X = np.array([[0.5, 1.2], [2.1, 0.4]])
    probs = model.predict_proba(X)
    assert probs.shape == (2, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)

    preds = model.predict(X)
    assert preds.shape == (2,)
    assert set(preds).issubset({0, 1})


def test_adaptive_drq_training_step():
    model = NoiseAwareAdaptiveDRQ(
        n_qubits=2,
        depth=1,
        noise_rate=0.0,
        epochs=3,
        batch_size=4,
        seed=42,
    )
    X_tr = np.array([[0.2, 0.3], [1.5, 2.0], [0.1, 0.4], [1.8, 2.2]])
    y_tr = np.array([0, 1, 0, 1])

    initial_loss = model.evaluate(X_tr, y_tr)["val_loss"]
    model.fit(X_tr, y_tr)
    metrics = model.evaluate(X_tr, y_tr)

    assert "accuracy" in metrics
    assert "balanced_accuracy" in metrics
    assert "macro_f1" in metrics
    assert len(model.history["train_loss"]) == 3
    assert metrics["val_loss"] <= initial_loss + 0.5
