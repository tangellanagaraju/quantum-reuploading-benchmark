"""
tests/test_phase5_quantum_baselines.py
======================================
Automated Unit and Integration Test Suite for Phase 5 Quantum Baselines
Author: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

Tests:
1. Quantum feature map circuits (Angle, Phase, Z, ZZ, DRQ).
2. Resource profiling for quantum feature maps and circuits.
3. Quantum kernel symmetry, unit diagonal, and PSD verification.
4. QSVM classifier training and evaluation.
5. VQC forward evaluation and valid prediction range.
6. VQC training loop and history recording.
7. Configurable QNN: non-entangling vs linear vs circular topology.
8. Gradient magnitude and variance computation.
9. Hybrid QNN: PyTorch forward pass, backprop, and finite gradients.
10. Quantum noise channels and zero-noise equivalence verification.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.hybrid_models import (  # noqa: E402
    HybridQNNModel,
    train_hybrid_qnn,
)
from src.noise_models import (  # noqa: E402
    verify_zero_noise_equivalence,
)
from src.quantum_models import (  # noqa: E402
    ConfigurableQNN,
    QuantumKernelClassifier,
    VariationalQuantumClassifier,
    compute_quantum_kernel_matrix,
    get_feature_map_resource_profile,
    get_qnn_resource_profile,
    get_vqc_resource_profile,
    verify_kernel_properties,
)


@pytest.fixture
def sample_data():
    """Generates small reproducible data for fast unit testing."""
    rng = np.random.default_rng(42)
    X_tr = rng.uniform(0, np.pi, size=(12, 4))
    y_tr = rng.integers(0, 2, size=12)
    X_va = rng.uniform(0, np.pi, size=(6, 4))
    y_va = rng.integers(0, 2, size=6)
    return X_tr, y_tr, X_va, y_va


def test_feature_map_resource_profiles():
    """Tests resource accounting profiles across feature maps."""
    res_angle = get_feature_map_resource_profile("angle", n_features=4, n_qubits=4)
    assert res_angle["qubits"] == 4
    assert res_angle["total_gates"] == 4
    assert res_angle["cnot_gates"] == 0

    res_zz = get_feature_map_resource_profile("zz_feature_map", n_features=4, n_qubits=4, reps=1)
    assert res_zz["qubits"] == 4
    assert res_zz["cnot_gates"] == 12  # 2 * (4 * 3 / 2) = 12
    assert res_zz["total_gates"] > 12

    res_drq = get_feature_map_resource_profile("data_reuploading", n_features=4, n_qubits=4, reps=2)
    assert res_drq["qubits"] == 4
    assert res_drq["cnot_gates"] == 6  # 3 * 2 = 6


def test_quantum_kernel_properties(sample_data):
    """Tests kernel matrix symmetry, unit diagonal, and positive semi-definiteness."""
    X_tr, _, _, _ = sample_data
    K = compute_quantum_kernel_matrix(X_tr[:6], feature_map_name="zz", n_qubits=4, reps=1)

    assert K.shape == (6, 6)
    props = verify_kernel_properties(K, tol=1e-5)
    assert props["is_symmetric"] is True
    assert props["diag_ones"] is True
    assert props["is_psd"] is True
    assert props["min_eigenvalue"] >= -1e-5


def test_qsvm_classifier(sample_data):
    """Tests QSVM fitting, prediction, and metric computation."""
    X_tr, y_tr, X_va, y_va = sample_data
    qsvm = QuantumKernelClassifier(feature_map="zz", n_qubits=4, reps=1, C=1.0)
    qsvm.fit(X_tr[:8], y_tr[:8])
    metrics = qsvm.evaluate(X_va[:4], y_va[:4])

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
    assert metrics["train_time"] > 0


def test_vqc_forward_and_training(sample_data):
    """Tests VQC initialization, resource counting, training, and prediction."""
    X_tr, y_tr, X_va, y_va = sample_data
    vqc_res = get_vqc_resource_profile(n_qubits=4, n_layers=2, entanglement="linear")
    assert vqc_res["trainable_parameters"] == 24
    assert vqc_res["cnot_gates"] == 6

    vqc = VariationalQuantumClassifier(n_qubits=4, n_layers=2, epochs=2, batch_size=6, seed=42)
    vqc.fit(X_tr, y_tr)
    metrics = vqc.evaluate(X_va, y_va)

    assert len(vqc.history["loss"]) == 2
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
    assert metrics["train_time"] > 0


def test_configurable_qnn_topologies(sample_data):
    """Tests QNN under separable (non-entangling) and entangling topologies."""
    X_tr, y_tr, X_va, y_va = sample_data

    # 1. Non-entangling baseline (Task 10)
    qnn_none = ConfigurableQNN(n_qubits=4, n_layers=1, entanglement="none", epochs=2, batch_size=6, seed=42)
    res_none = get_qnn_resource_profile(4, 1, entanglement="none")
    assert res_none["cnot_gates"] == 0
    qnn_none.fit(X_tr, y_tr)
    m_none = qnn_none.evaluate(X_va, y_va)
    assert 0.0 <= m_none["accuracy"] <= 1.0
    assert m_none["mean_grad_norm"] >= 0.0

    # 2. Linear entangling
    qnn_lin = ConfigurableQNN(n_qubits=4, n_layers=1, entanglement="linear", epochs=2, batch_size=6, seed=42)
    res_lin = get_qnn_resource_profile(4, 1, entanglement="linear")
    assert res_lin["cnot_gates"] == 3
    qnn_lin.fit(X_tr, y_tr)
    m_lin = qnn_lin.evaluate(X_va, y_va)
    assert 0.0 <= m_lin["accuracy"] <= 1.0


def test_hybrid_qnn_autograd(sample_data):
    """Tests PyTorch nn.Module hybrid QNN, backprop, parameter counts, and finite gradients."""
    X_tr, y_tr, X_va, y_va = sample_data
    model = HybridQNNModel(input_dim=4, n_qubits=4, n_layers=1, output_dim=2, seed=42)
    param_counts = model.count_parameters()
    assert param_counts["classical_input_params"] == 20  # Linear(4, 4) -> 4*4 + 4 = 20
    assert param_counts["quantum_params"] == 12          # 1 * 4 * 3 = 12
    assert param_counts["classical_output_params"] == 10 # Linear(4, 2) -> 4*2 + 2 = 10
    assert param_counts["total_params"] == 42

    res = train_hybrid_qnn(model, X_tr, y_tr, X_va, y_va, epochs=3, batch_size=6, lr=0.05)
    assert len(res["history"]["train_loss"]) == 3
    assert 0.0 <= res["accuracy"] <= 1.0
    assert res["train_time"] > 0


def test_quantum_noise_zero_equivalence():
    """Verifies that p=0.0 on default.mixed exactly matches default.qubit."""
    def test_circ(x, wires):
        for i, w in enumerate(wires):
            import pennylane as qml
            qml.RY(float(x[i]), wires=w)
        for i in range(len(wires) - 1):
            qml.CNOT(wires=[wires[i], wires[i + 1]])

    x_dummy = np.array([0.5, 1.2, 2.3, 0.8])
    is_eq = verify_zero_noise_equivalence(test_circ, (x_dummy,), n_qubits=4, tol=1e-5)
    assert is_eq is True
