"""Reusable linear-algebra and quantum-math utilities for Phase 3 foundations."""

from __future__ import annotations

from collections.abc import Callable
from functools import reduce

import numpy as np
from numpy.typing import NDArray

ComplexArray = NDArray[np.complex128]


def normalize_state(vec: NDArray[np.complexfloating] | NDArray[np.floating]) -> ComplexArray:
    """Normalize a statevector in C^d so its L2 norm equals 1."""
    arr = np.asarray(vec, dtype=np.complex128)
    norm = float(np.linalg.norm(arr))
    if np.isclose(norm, 0.0):
        raise ValueError("Cannot normalize the zero vector.")
    return arr / norm


def inner_product(bra_vec: NDArray, ket_vec: NDArray) -> complex:
    """Compute Dirac inner product <bra|ket> = sum_i conj(bra_i) * ket_i."""
    return complex(np.vdot(np.asarray(bra_vec, dtype=np.complex128), np.asarray(ket_vec, dtype=np.complex128)))


def outer_product(ket_vec: NDArray, bra_vec: NDArray) -> ComplexArray:
    """Compute Dirac outer product |ket><bra|."""
    return np.outer(
        np.asarray(ket_vec, dtype=np.complex128),
        np.asarray(bra_vec, dtype=np.complex128).conj(),
    )


def tensor_product(*operators_or_states: NDArray) -> ComplexArray:
    """Compute the multi-factor Kronecker (tensor) product left-to-right."""
    if not operators_or_states:
        raise ValueError("At least one array is required for tensor_product.")
    arrays = [np.asarray(op, dtype=np.complex128) for op in operators_or_states]
    return reduce(np.kron, arrays)


def is_hermitian(matrix: NDArray, atol: float = 1e-9) -> bool:
    """Return True if matrix satisfies H == H^dagger within tolerance."""
    mat = np.asarray(matrix, dtype=np.complex128)
    return mat.ndim == 2 and mat.shape[0] == mat.shape[1] and bool(np.allclose(mat, mat.conj().T, atol=atol))


def is_unitary(matrix: NDArray, atol: float = 1e-9) -> bool:
    """Return True if matrix satisfies U^dagger U == I within tolerance."""
    mat = np.asarray(matrix, dtype=np.complex128)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        return False
    eye = np.eye(mat.shape[0], dtype=np.complex128)
    return bool(np.allclose(mat.conj().T @ mat, eye, atol=atol))


def born_probabilities(state: NDArray) -> NDArray[np.float64]:
    """Compute computational-basis Born probabilities |c_k|^2 from a statevector."""
    vec = np.asarray(state, dtype=np.complex128).ravel()
    return np.real(vec * vec.conj()).astype(np.float64)


def expectation_value(state_or_rho: NDArray, observable: NDArray) -> float:
    """Compute real expectation value <psi|O|psi> or Tr(rho O) for a Hermitian observable."""
    obs = np.asarray(observable, dtype=np.complex128)
    if not is_hermitian(obs):
        raise ValueError("Observable must be Hermitian.")
    arr = np.asarray(state_or_rho, dtype=np.complex128)
    if arr.ndim == 1:
        val = np.vdot(arr, obs @ arr)
    elif arr.ndim == 2:
        val = np.trace(arr @ obs)
    else:
        raise ValueError("Input must be a 1D statevector or 2D density matrix.")
    return float(np.real(val))


def density_matrix(state: NDArray) -> ComplexArray:
    """Form pure-state density operator rho = |psi><psi|."""
    vec = normalize_state(np.asarray(state, dtype=np.complex128).ravel())
    return np.outer(vec, vec.conj())


def purity(rho: NDArray) -> float:
    """Compute state purity Tr(rho^2)."""
    mat = np.asarray(rho, dtype=np.complex128)
    return float(np.real(np.trace(mat @ mat)))


def is_valid_density_matrix(rho: NDArray, atol: float = 1e-8) -> bool:
    """Return True if rho is Hermitian, positive semidefinite, and has unit trace."""
    mat = np.asarray(rho, dtype=np.complex128)
    if not is_hermitian(mat, atol=atol):
        return False
    if not np.isclose(np.real(np.trace(mat)), 1.0, atol=atol):
        return False
    evals = np.linalg.eigvalsh(mat)
    return bool(np.all(evals >= -atol))


def partial_trace(
    state_or_rho: NDArray,
    keep: int | tuple[int, ...] | list[int],
    dims: tuple[int, ...] | list[int],
) -> ComplexArray:
    """Compute reduced density matrix by tracing out all subsystems not in ``keep``.

    Parameters
    ----------
    state_or_rho:
        Either a 1-D state vector of length prod(dims) or a 2-D density matrix
        of shape (prod(dims), prod(dims)).
    keep:
        Index (or indices) of the subsystems to *retain*.  Accepts an int or a
        sequence of ints.
    dims:
        Dimensions of each subsystem, e.g. ``[2, 2]`` for two qubits.
    """
    # Normalise `keep` to a sorted tuple of ints
    if isinstance(keep, (int, np.integer)):
        keep_sorted: tuple[int, ...] = (int(keep),)
    else:
        keep_sorted = tuple(sorted(int(k) for k in keep))

    dims_t = tuple(dims)
    n_sub = len(dims_t)

    # Convert state vector -> density matrix if needed
    mat = np.asarray(state_or_rho, dtype=np.complex128)
    if mat.ndim == 1:
        mat = np.outer(mat, mat.conj())

    trace_out = [i for i in range(n_sub) if i not in keep_sorted]
    reshaped = mat.reshape(*dims_t, *dims_t)
    # Trace out subsystems from highest index to lowest so axes shift predictably
    for offset, idx in enumerate(sorted(trace_out, reverse=True)):
        cur_n = n_sub - offset
        reshaped = np.trace(reshaped, axis1=idx, axis2=idx + cur_n)
    kept_dim = int(np.prod([dims_t[i] for i in keep_sorted])) if keep_sorted else 1
    return reshaped.reshape(kept_dim, kept_dim)


def von_neumann_entropy(rho: NDArray, base: float = 2.0, atol: float = 1e-12) -> float:
    """Compute von Neumann entropy S(rho) = -Tr(rho log_base rho) in bits (base=2)."""
    mat = np.asarray(rho, dtype=np.complex128)
    evals = np.linalg.eigvalsh(mat)
    evals = np.real(evals)
    positive = evals[evals > atol]
    if positive.size == 0:
        return 0.0
    return float(-np.sum(positive * (np.log(positive) / np.log(base))))


def state_fidelity_pure(psi: NDArray, phi_or_rho: NDArray) -> float:
    """Compute pure-state fidelity F(|psi>, |phi>) = |<psi|phi>|^2.

    Both ``psi`` and ``phi_or_rho`` may be provided as:
    - 1-D state vectors (kets): F = |<psi|phi>|^2
    - 2-D density matrices:    F = <psi|rho|psi>

    Parameters
    ----------
    psi:
        Target pure state vector (1-D) or density matrix (2-D).
    phi_or_rho:
        Second state — either a ket (1-D) or density matrix (2-D).
    """
    bra = normalize_state(np.asarray(psi, dtype=np.complex128).ravel())
    other = np.asarray(phi_or_rho, dtype=np.complex128)
    if other.ndim == 1:
        # Both are kets: F = |<psi|phi>|^2
        ket = normalize_state(other.ravel())
        return float(abs(np.vdot(bra, ket)) ** 2)
    elif other.ndim == 2:
        # Second argument is a density matrix: F = <psi|rho|psi>
        return float(np.real(np.vdot(bra, other @ bra)))
    else:
        raise ValueError("phi_or_rho must be a 1-D ket or 2-D density matrix.")


def parameter_shift_gradient(fn: Callable[[float], float], theta: float, shift: float = np.pi / 2.0) -> float:
    """Compute exact 2-term parameter-shift derivative for Pauli-generated rotations."""
    return 0.5 * (fn(theta + shift) - fn(theta - shift))

