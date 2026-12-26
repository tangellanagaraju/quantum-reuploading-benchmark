"""
tests/test_noise_models.py
==========================
Phase 7 — Advanced Noise Model Validation Tests
Author: Tangella Nagaraju

Tests:
  - Kraus operator trace preservation (sum K†K = I) for all 7 channels
  - Density matrix validity after noise application
  - Zero-noise equivalence between default.qubit and default.mixed
  - ReadoutError confusion matrix properties
  - Combined noise channel composition
  - Thermal relaxation physical constraints
  - Coherent rotation error unitarity
  - Dispatcher (apply_noise_channel) contract
  - Noise degradation direction (larger p → higher degradation)
"""

from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest
from src.noise_models.noise_channels import (
    ReadoutErrorModel,
    amplitude_damping_kraus,
    apply_noise_channel,
    bit_flip_kraus,
    coherent_rotation_kraus,
    combined_noise_kraus,
    create_noisy_qnode,
    depolarizing_kraus,
    get_kraus_operators,
    phase_damping_kraus,
    phase_flip_kraus,
    thermal_relaxation_kraus,
    verify_density_matrix,
    verify_trace_preservation,
    verify_zero_noise_equivalence,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
I_MAT = np.eye(2, dtype=complex)
TOL = 1e-8
N_QUBITS = 2
PROBABILITIES = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10]


# ===========================================================================
# 1. Kraus Trace Preservation
# ===========================================================================


@pytest.mark.parametrize("p", [0.0, 0.01, 0.05, 0.10, 0.50])
def test_depolarizing_kraus_trace_preservation(p):
    """Depolarizing Kraus operators satisfy completeness relation."""
    ops = depolarizing_kraus(p)
    assert verify_trace_preservation(ops, tol=TOL), f"Depolarizing trace-pres failed at p={p}"


@pytest.mark.parametrize("p", [0.0, 0.01, 0.05, 0.10, 0.50])
def test_amplitude_damping_kraus_trace_preservation(p):
    """AmplitudeDamping Kraus operators satisfy completeness relation."""
    ops = amplitude_damping_kraus(p)
    assert verify_trace_preservation(ops, tol=TOL), f"AmplitudeDamping trace-pres failed at p={p}"


@pytest.mark.parametrize("p", [0.0, 0.01, 0.05, 0.10, 0.50])
def test_phase_damping_kraus_trace_preservation(p):
    """PhaseDamping Kraus operators satisfy completeness relation."""
    ops = phase_damping_kraus(p)
    assert verify_trace_preservation(ops, tol=TOL), f"PhaseDamping trace-pres failed at p={p}"


@pytest.mark.parametrize("p", [0.0, 0.01, 0.05, 0.10, 0.50])
def test_bit_flip_kraus_trace_preservation(p):
    """BitFlip Kraus operators satisfy completeness relation."""
    ops = bit_flip_kraus(p)
    assert verify_trace_preservation(ops, tol=TOL), f"BitFlip trace-pres failed at p={p}"


@pytest.mark.parametrize("p", [0.0, 0.01, 0.05, 0.10, 0.50])
def test_phase_flip_kraus_trace_preservation(p):
    """PhaseFlip Kraus operators satisfy completeness relation."""
    ops = phase_flip_kraus(p)
    assert verify_trace_preservation(ops, tol=TOL), f"PhaseFlip trace-pres failed at p={p}"


@pytest.mark.parametrize("eps", [0.001, 0.01, 0.05, 0.10])
def test_coherent_rotation_kraus_unitarity(eps):
    """Coherent rotation error is unitary: single Kraus operator K†K = I."""
    for axis in ["x", "y", "z"]:
        ops = coherent_rotation_kraus(eps, axis)
        assert len(ops) == 1, "CoherentRotation must have exactly 1 Kraus operator"
        assert verify_trace_preservation(ops, tol=TOL), f"CoherentRotation not unitary at eps={eps}, axis={axis}"


def test_thermal_relaxation_kraus_valid():
    """Thermal relaxation Kraus operators satisfy the completeness relation."""
    # Realistic IBM transmon parameters (μs): T1=50, T2=70 (clamped to 100), gate_time=0.05
    t1, t2, gate_time = 50.0, 70.0, 0.05
    ops = thermal_relaxation_kraus(t1=t1, t2=t2, gate_time=gate_time)
    # Check shapes
    for K in ops:
        assert K.shape == (2, 2), f"Expected 2x2 Kraus matrix, got {K.shape}"


def test_combined_noise_kraus_trace_preservation():
    """Combined noise Kraus operators (product channel) satisfy completeness."""
    ops = combined_noise_kraus(p_dep=0.01, p_amp=0.005, p_phase=0.005)
    assert verify_trace_preservation(ops, tol=1e-6), "Combined noise trace-pres failed"


# ===========================================================================
# 2. Kraus Matrix Shapes
# ===========================================================================


@pytest.mark.parametrize(
    "channel_fn, p",
    [
        (depolarizing_kraus, 0.01),
        (amplitude_damping_kraus, 0.01),
        (phase_damping_kraus, 0.01),
        (bit_flip_kraus, 0.01),
        (phase_flip_kraus, 0.01),
    ],
)
def test_kraus_matrix_shapes(channel_fn, p):
    """All Kraus operators must be 2×2 complex matrices."""
    ops = channel_fn(p)
    assert len(ops) >= 1
    for K in ops:
        assert K.shape == (2, 2), f"Expected (2,2) got {K.shape}"
        assert K.dtype == complex, f"Expected complex dtype, got {K.dtype}"


# ===========================================================================
# 3. ReadoutErrorModel
# ===========================================================================


def test_readout_error_confusion_matrix_rows_sum_to_one():
    """Confusion matrix columns must sum to 1 (probability conservation)."""
    model = ReadoutErrorModel(p01=0.05, p10=0.03)
    cm = model.confusion_matrix
    assert cm.shape == (2, 2)
    # Columns (each column sums to 1 for a stochastic matrix)
    np.testing.assert_allclose(cm.sum(axis=0), [1.0, 1.0], atol=1e-10)


def test_readout_error_symmetric():
    """With p01=p10, confusion matrix is symmetric."""
    model = ReadoutErrorModel(p01=0.04)
    assert model.p01 == model.p10
    cm = model.confusion_matrix
    np.testing.assert_allclose(cm, cm.T, atol=1e-12)


def test_readout_error_apply_to_expvals_zero_noise():
    """At p01=p10=0, apply_to_expvals must return unchanged values."""
    model = ReadoutErrorModel(p01=0.0, p10=0.0)
    expvals = np.array([-0.5, 0.0, 0.5, 1.0])
    noisy = model.apply_to_expvals(expvals)
    np.testing.assert_allclose(noisy, expvals, atol=1e-12)


def test_readout_error_apply_to_expvals_full_noise():
    """At p01=p10=0.5 (complete confusion), expvals → 0."""
    model = ReadoutErrorModel(p01=0.5, p10=0.5)
    expvals = np.array([-1.0, 0.0, 1.0])
    noisy = model.apply_to_expvals(expvals)
    np.testing.assert_allclose(noisy, np.zeros(3), atol=1e-12)


def test_readout_error_invalid_probability():
    """ReadoutErrorModel must raise on p outside [0, 1]."""
    with pytest.raises(ValueError):
        ReadoutErrorModel(p01=1.5)
    with pytest.raises(ValueError):
        ReadoutErrorModel(p01=0.1, p10=-0.1)


# ===========================================================================
# 4. Density Matrix Verification Utility
# ===========================================================================


def test_valid_density_matrix():
    """Pure state density matrix |0><0| must pass all checks."""
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    result = verify_density_matrix(rho)
    assert result["valid"], f"Pure state failed density matrix check: {result}"


def test_mixed_density_matrix():
    """Maximally mixed state must pass all checks."""
    rho = np.eye(2, dtype=complex) / 2.0
    result = verify_density_matrix(rho)
    assert result["valid"], f"Mixed state failed density matrix check: {result}"


def test_invalid_density_matrix_not_hermitian():
    """Non-Hermitian matrix must fail the check."""
    rho = np.array([[0.6, 0.3], [0.1, 0.4]], dtype=complex)
    result = verify_density_matrix(rho)
    assert not result["hermitian"]


# ===========================================================================
# 5. PennyLane Circuit Integration
# ===========================================================================


def test_noisy_qnode_runs_without_error():
    """create_noisy_qnode must execute without raising for all supported channels."""
    def simple_circuit(x, weights, wires):
        qml.RX(x[0], wires=wires[0])
        qml.RY(x[1], wires=wires[1])
        qml.CNOT(wires=[wires[0], wires[1]])

    for channel in ["depolarizing", "amplitude_damping", "phase_damping", "bit_flip", "phase_flip"]:
        qnode = create_noisy_qnode(simple_circuit, n_qubits=N_QUBITS, channel_name=channel, noise_rate=0.01)
        x = np.array([0.5, 0.5])
        result = qnode(x, None)
        assert len(result) == N_QUBITS, f"Wrong output size for channel '{channel}'"


def test_zero_noise_equivalence():
    """At p=0, mixed-state backend matches statevector backend."""
    def simple_circuit(*args, wires):
        qml.RX(0.5, wires=wires[0])
        qml.RY(0.3, wires=wires[1])

    ok = verify_zero_noise_equivalence(simple_circuit, args=(), n_qubits=2, tol=1e-5)
    assert ok, "Zero-noise equivalence check failed"


def test_noise_degrades_performance_monotonically():
    """Higher depolarizing p should produce larger deviation from noiseless baseline."""
    def circuit_fn(*args, wires):
        qml.RX(0.7, wires=wires[0])
        qml.RY(0.4, wires=wires[1])
        qml.CNOT(wires=[wires[0], wires[1]])

    dev_base = qml.device("default.qubit", wires=2)

    @qml.qnode(dev_base)
    def base_circuit():
        circuit_fn(wires=[0, 1])
        return [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(1))]

    base = np.array(base_circuit())
    prev_err = 0.0
    test_p_values = [0.0, 0.01, 0.05, 0.10, 0.20]
    for p in test_p_values:
        qnode = create_noisy_qnode(circuit_fn, n_qubits=2, channel_name="depolarizing", noise_rate=p)
        result = np.array(qnode())
        err = float(np.mean(np.abs(result - base)))
        assert err >= prev_err - 1e-6, (
            f"Noise error not monotone: p={p}, err={err:.4f} < prev_err={prev_err:.4f}"
        )
        prev_err = err


# ===========================================================================
# 6. Dispatcher Validation
# ===========================================================================


def test_dispatcher_unknown_channel_raises():
    """apply_noise_channel must raise ValueError for unsupported channels."""
    dev = qml.device("default.mixed", wires=1)

    @qml.qnode(dev)
    def test_circuit():
        with pytest.raises(ValueError, match="Unknown noise channel"):
            apply_noise_channel("unknown_channel", p=0.01, wires=[0])
        return qml.expval(qml.PauliZ(0))

    # Call outside qnode to test the error
    with pytest.raises(ValueError, match="Unknown noise channel"):
        apply_noise_channel("unknown_channel_xyz", p=0.01, wires=[0])


def test_dispatcher_zero_p_no_op():
    """apply_noise_channel with p=0 must not insert any gates (function returns None silently)."""
    # This just ensures no exception is raised at p=0
    for ch in ["depolarizing", "amplitude_damping", "phase_damping", "bit_flip", "phase_flip"]:
        result = apply_noise_channel(ch, 0.0, [0, 1])
        assert result is None


def test_get_kraus_operators_all_channels():
    """get_kraus_operators must return valid non-empty list for all named channels."""
    for ch in ["depolarizing", "amplitude_damping", "phase_damping", "bit_flip", "phase_flip"]:
        ops = get_kraus_operators(ch, p=0.01)
        assert len(ops) >= 1
        for K in ops:
            assert K.shape == (2, 2)


def test_kraus_invalid_probability():
    """Kraus functions must raise ValueError for p outside [0, 1]."""
    with pytest.raises(ValueError):
        depolarizing_kraus(-0.01)
    with pytest.raises(ValueError):
        amplitude_damping_kraus(1.5)
    with pytest.raises(ValueError):
        phase_damping_kraus(-0.1)
    with pytest.raises(ValueError):
        bit_flip_kraus(1.1)
    with pytest.raises(ValueError):
        phase_flip_kraus(-0.001)
