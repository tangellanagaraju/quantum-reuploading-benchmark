"""Extended unit tests for mathematical foundations — Phase 2 additions.

New tests cover:
- partial_trace on Bell state -> maximally mixed qubit-0
- von_neumann_entropy for pure and mixed states
- state_fidelity_pure for ideal vs. noisy Bell state
- All four Bell states
- GHZ state qubit-0 entropy = 1.0 bit
- W state qubit-0 entropy ≈ 0.9183 bits
- is_valid_density_matrix for valid and invalid density matrices
"""

from __future__ import annotations

import numpy as np
from src.utils.math_foundations import (
    density_matrix,
    is_valid_density_matrix,
    partial_trace,
    state_fidelity_pure,
    von_neumann_entropy,
)

# ---------------------------------------------------------------------------
# Bell states (2-qubit computational basis)
# ---------------------------------------------------------------------------

_00 = np.array([1, 0, 0, 0], dtype=complex)
_01 = np.array([0, 1, 0, 0], dtype=complex)
_10 = np.array([0, 0, 1, 0], dtype=complex)
_11 = np.array([0, 0, 0, 1], dtype=complex)

PHI_PLUS  = (_00 + _11) / np.sqrt(2)   # |Phi+>
PHI_MINUS = (_00 - _11) / np.sqrt(2)   # |Phi->
PSI_PLUS  = (_01 + _10) / np.sqrt(2)   # |Psi+>
PSI_MINUS = (_01 - _10) / np.sqrt(2)   # |Psi->


class TestPartialTrace:
    """Tests for partial_trace on 2-qubit and 3-qubit systems."""

    def test_bell_phi_plus_qubit0_is_maximally_mixed(self):
        """Tracing out qubit 1 from Phi+ gives maximally mixed state on qubit 0."""
        rho_A = partial_trace(PHI_PLUS, keep=0, dims=[2, 2])
        expected = np.eye(2) / 2
        assert np.allclose(rho_A, expected, atol=1e-10)

    def test_bell_phi_plus_qubit1_is_maximally_mixed(self):
        """Tracing out qubit 0 from Phi+ gives maximally mixed state on qubit 1."""
        rho_B = partial_trace(PHI_PLUS, keep=1, dims=[2, 2])
        expected = np.eye(2) / 2
        assert np.allclose(rho_B, expected, atol=1e-10)

    def test_separable_state_qubit0_pure(self):
        """Tracing out qubit 1 from product state |0>|1> gives pure |0><0|."""
        ket0 = np.array([1, 0], dtype=complex)
        ket1 = np.array([0, 1], dtype=complex)
        product_state = np.kron(ket0, ket1)
        rho_A = partial_trace(product_state, keep=0, dims=[2, 2])
        expected = np.array([[1, 0], [0, 0]], dtype=complex)
        assert np.allclose(rho_A, expected, atol=1e-10)

    def test_ghz_qubit0_is_maximally_mixed(self):
        """Tracing out qubits 1,2 from |GHZ> gives maximally mixed state on qubit 0."""
        ghz = np.zeros(8, dtype=complex)
        ghz[0] = 1 / np.sqrt(2)   # |000>
        ghz[7] = 1 / np.sqrt(2)   # |111>
        rho_A = partial_trace(ghz, keep=0, dims=[2, 2, 2])
        expected = np.eye(2) / 2
        assert np.allclose(rho_A, expected, atol=1e-10)

    def test_all_bell_states_qubit0_maximally_mixed(self):
        """All four Bell states have maximally mixed reduced state on qubit 0."""
        expected = np.eye(2) / 2
        for name, state in [("Phi+", PHI_PLUS), ("Phi-", PHI_MINUS),
                             ("Psi+", PSI_PLUS), ("Psi-", PSI_MINUS)]:
            rho_A = partial_trace(state, keep=0, dims=[2, 2])
            assert np.allclose(rho_A, expected, atol=1e-10), \
                f"Bell state |{name}> reduced state is not maximally mixed"


class TestVonNeumannEntropy:
    """Tests for von_neumann_entropy."""

    def test_pure_state_entropy_is_zero(self):
        """Pure state density matrix has zero von Neumann entropy."""
        ket0 = np.array([1, 0], dtype=complex)
        rho_pure = density_matrix(ket0)
        s = von_neumann_entropy(rho_pure)
        assert np.isclose(s, 0.0, atol=1e-10)

    def test_maximally_mixed_entropy_is_one_bit(self):
        """Maximally mixed 2-level state has entropy = 1 bit."""
        rho_mixed = np.eye(2) / 2
        s = von_neumann_entropy(rho_mixed)
        assert np.isclose(s, 1.0, atol=1e-10)

    def test_bell_state_entanglement_entropy_is_one_bit(self):
        """Reduced state of Bell |Phi+> has entropy = 1 bit."""
        rho_A = partial_trace(PHI_PLUS, keep=0, dims=[2, 2])
        s = von_neumann_entropy(rho_A)
        assert np.isclose(s, 1.0, atol=1e-10)

    def test_separable_state_entropy_is_zero(self):
        """Separable product state |0>|0> has entropy = 0 on each subsystem."""
        ket0 = np.array([1, 0], dtype=complex)
        product_state = np.kron(ket0, ket0)
        rho_A = partial_trace(product_state, keep=0, dims=[2, 2])
        s = von_neumann_entropy(rho_A)
        assert np.isclose(s, 0.0, atol=1e-10)

    def test_ghz_qubit0_entropy_is_one_bit(self):
        """GHZ state reduced to qubit 0 has von Neumann entropy = 1 bit."""
        ghz = np.zeros(8, dtype=complex)
        ghz[0] = 1 / np.sqrt(2)
        ghz[7] = 1 / np.sqrt(2)
        rho_A = partial_trace(ghz, keep=0, dims=[2, 2, 2])
        s = von_neumann_entropy(rho_A)
        assert np.isclose(s, 1.0, atol=1e-10)

    def test_w_state_qubit0_entropy_approx_0918_bits(self):
        """W state reduced to qubit 0 has von Neumann entropy ≈ 0.9183 bits.

        |W> = (|001> + |010> + |100>) / sqrt(3)
        Qubit-0 reduced state: rho_0 = diag(1/3, 2/3)
        S = -(1/3)*log2(1/3) - (2/3)*log2(2/3) ≈ 0.9183 bits
        """
        w = np.zeros(8, dtype=complex)
        w[1] = 1 / np.sqrt(3)   # |001>
        w[2] = 1 / np.sqrt(3)   # |010>
        w[4] = 1 / np.sqrt(3)   # |100>
        rho_A = partial_trace(w, keep=0, dims=[2, 2, 2])
        s = von_neumann_entropy(rho_A)
        expected = -(1 / 3) * np.log2(1 / 3) - (2 / 3) * np.log2(2 / 3)
        assert np.isclose(s, expected, atol=1e-5), \
            f"W state entropy: {s:.6f}, expected: {expected:.6f}"


class TestStateFidelityPure:
    """Tests for state_fidelity_pure."""

    def test_self_fidelity_is_one(self):
        """Fidelity of a state with itself is 1."""
        for state in [PHI_PLUS, PHI_MINUS, PSI_PLUS, PSI_MINUS]:
            f = state_fidelity_pure(state, state)
            assert np.isclose(f, 1.0, atol=1e-10)

    def test_orthogonal_bell_states_fidelity_zero(self):
        """Bell states are orthogonal: fidelity between different Bell states = 0."""
        pairs = [
            (PHI_PLUS, PHI_MINUS), (PHI_PLUS, PSI_PLUS), (PHI_PLUS, PSI_MINUS),
            (PHI_MINUS, PSI_PLUS), (PHI_MINUS, PSI_MINUS), (PSI_PLUS, PSI_MINUS),
        ]
        for a, b in pairs:
            f = state_fidelity_pure(a, b)
            assert np.isclose(f, 0.0, atol=1e-10), \
                f"Non-zero fidelity between orthogonal Bell states: {f}"

    def test_noisy_bell_state_fidelity_between_zero_and_one(self):
        """A depolarized Bell state has fidelity strictly between 0 and 1."""
        # Simple model: noisy = (1-p)*phi_plus + p * maximally_mixed
        # For pure-state fidelity approximation: use a rotated state
        angle = 0.3
        # Rotate phi_plus slightly with global phase
        noisy_state = np.cos(angle) * PHI_PLUS + np.sin(angle) * PHI_MINUS
        noisy_state /= np.linalg.norm(noisy_state)
        f = state_fidelity_pure(PHI_PLUS, noisy_state)
        assert 0.0 < f < 1.0

    def test_fidelity_symmetry(self):
        """Fidelity is symmetric: F(a, b) = F(b, a)."""
        f_ab = state_fidelity_pure(PHI_PLUS, PSI_PLUS)
        f_ba = state_fidelity_pure(PSI_PLUS, PHI_PLUS)
        assert np.isclose(f_ab, f_ba, atol=1e-10)


class TestIsValidDensityMatrix:
    """Tests for is_valid_density_matrix."""

    def test_pure_state_density_matrix_is_valid(self):
        ket0 = np.array([1, 0], dtype=complex)
        rho = density_matrix(ket0)
        assert is_valid_density_matrix(rho)

    def test_maximally_mixed_is_valid(self):
        rho = np.eye(2, dtype=complex) / 2
        assert is_valid_density_matrix(rho)

    def test_negative_eigenvalue_is_invalid(self):
        rho_bad = np.array([[1.1, 0], [0, -0.1]], dtype=complex)
        assert not is_valid_density_matrix(rho_bad)

    def test_non_unit_trace_is_invalid(self):
        rho_bad = np.array([[0.6, 0], [0, 0.6]], dtype=complex)
        assert not is_valid_density_matrix(rho_bad)

    def test_non_hermitian_is_invalid(self):
        rho_bad = np.array([[0.5, 0.3j], [0.0, 0.5]], dtype=complex)
        assert not is_valid_density_matrix(rho_bad)
