"""Unit tests for Phase 1 environment verification and Phase 3 mathematical foundations."""

from __future__ import annotations

import numpy as np
import pytest
from scripts.verify_setup import check_packages, run_smoke_tests
from src.utils.math_foundations import (
    born_probabilities,
    density_matrix,
    expectation_value,
    inner_product,
    is_hermitian,
    is_unitary,
    normalize_state,
    outer_product,
    parameter_shift_gradient,
    purity,
    tensor_product,
)


def test_verify_setup_packages_and_smoke() -> None:
    """Verify all required environment packages and backend smoke tests pass."""
    versions, missing = check_packages()
    assert not missing, f"Missing required packages: {missing}"
    assert "PennyLane" in versions and "Qiskit Aer" in versions

    smoke = run_smoke_tests()
    assert smoke["pytorch_cpu_autograd"].startswith("PASS")
    assert smoke["pennylane_default.qubit"].startswith("PASS")
    assert smoke["pennylane_lightning.qubit"].startswith("PASS")
    assert smoke["qiskit_aer_bell"].startswith("PASS")


def test_complex_inner_outer_and_born_rule() -> None:
    """Verify normalization, inner/outer products, and Born probability sum."""
    psi = normalize_state(np.array([1.0, 1j]))
    probs = born_probabilities(psi)
    assert np.allclose(probs, [0.5, 0.5])
    assert np.isclose(inner_product(psi, psi), 1.0 + 0.0j)

    ket_0 = np.array([1.0, 0.0])
    ket_1 = np.array([0.0, 1.0])
    assert np.isclose(inner_product(ket_0, ket_1), 0.0)
    proj_0 = outer_product(ket_0, ket_0)
    assert np.allclose(proj_0 @ proj_0, proj_0)


def test_hermitian_unitary_and_eigenvalues() -> None:
    """Verify Pauli/rotation unitarity, Hermiticity, and real eigenvalues."""
    theta = 0.65
    ry = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    pauli_y = np.array([[0.0, -1j], [1j, 0.0]])
    pauli_z = np.array([[1.0, 0.0], [0.0, -1.0]])

    assert is_unitary(ry)
    assert is_unitary(pauli_y)
    assert is_hermitian(pauli_y)
    assert not is_hermitian(np.array([[0.0, 1.0], [0.0, 0.0]]))

    evals = np.linalg.eigvalsh(pauli_y)
    assert np.allclose(evals, [-1.0, 1.0])

    psi = ry @ np.array([1.0, 0.0])
    assert np.isclose(expectation_value(psi, pauli_z), np.cos(theta))


def test_tensor_product_density_matrix_and_parameter_shift() -> None:
    """Verify multi-qubit tensor products, depolarized purity, and parameter-shift rule."""
    ket_0 = np.array([1.0, 0.0])
    ket_1 = np.array([0.0, 1.0])
    ket_01 = tensor_product(ket_0, ket_1)
    assert np.allclose(ket_01, [0.0, 1.0, 0.0, 0.0])

    rho_pure = density_matrix(ket_0)
    assert np.isclose(purity(rho_pure), 1.0)
    rho_depol = 0.8 * rho_pure + 0.2 * np.eye(2) / 2.0
    assert np.isclose(purity(rho_depol), 0.82)

    pauli_z = np.array([[1.0, 0.0], [0.0, -1.0]])

    def f(angle: float) -> float:
        ry = np.array([[np.cos(angle / 2), -np.sin(angle / 2)], [np.sin(angle / 2), np.cos(angle / 2)]])
        return expectation_value(ry @ ket_0, pauli_z)

    theta = 0.9
    assert np.isclose(parameter_shift_gradient(f, theta), -np.sin(theta), atol=1e-9)

    with pytest.raises(ValueError):
        normalize_state(np.zeros(2))

