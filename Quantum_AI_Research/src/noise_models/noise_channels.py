"""
src/noise_models/noise_channels.py
===================================
Advanced Quantum Noise Channels – Extended Library
Author: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

Implements 9 physical noise channels with Kraus operators:
  1.  DepolarizingChannel      – symmetric Pauli noise
  2.  AmplitudeDamping          – T1 energy relaxation
  3.  PhaseDamping              – T2 pure dephasing
  4.  BitFlip                   – X-error channel
  5.  PhaseFlip                 – Z-error channel
  6.  ReadoutError              – classical SPAM / measurement confusion
  7.  CombinedNoise             – depolarizing + amplitude damping + phase damping
  8.  ThermalRelaxation         – T1/T2 thermal relaxation with Lindblad model
  9.  CoherentRotationError     – systematic over/under-rotation (SU(2) rotation)

Each channel exposes:
  - kraus_operators(p) -> list[np.ndarray]   (2×2 Kraus matrices)
  - apply(p, wires)                           (PennyLane circuit insertion)
  - trace_preserving_check(p)                 (sum K†K == I verification)

Additionally provides:
  - apply_noise_channel(channel_name, p, wires)   – dispatcher
  - create_noisy_qnode(...)                        – factory for mixed-state QNodes
  - verify_zero_noise_equivalence(...)             – validation utility
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pennylane as qml

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
I_MAT = np.eye(2, dtype=complex)
X_MAT = np.array([[0, 1], [1, 0]], dtype=complex)
Y_MAT = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z_MAT = np.array([[1, 0], [0, -1]], dtype=complex)


# ===========================================================================
# 1. Depolarizing Channel
# ===========================================================================

def depolarizing_kraus(p: float) -> list[np.ndarray]:
    """Kraus operators for the depolarizing channel.

    K0 = sqrt(1 - p) * I
    K1 = sqrt(p/3) * X
    K2 = sqrt(p/3) * Y
    K3 = sqrt(p/3) * Z
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"Depolarizing p must be in [0, 1], got {p}")
    return [
        np.sqrt(1.0 - p) * I_MAT,
        np.sqrt(p / 3.0) * X_MAT,
        np.sqrt(p / 3.0) * Y_MAT,
        np.sqrt(p / 3.0) * Z_MAT,
    ]


def apply_depolarizing(p: float, wires: list[int]) -> None:
    """Insert PennyLane DepolarizingChannel on each wire."""
    if p <= 0.0:
        return
    for w in wires:
        qml.DepolarizingChannel(p, wires=w)


# ===========================================================================
# 2. Amplitude Damping Channel
# ===========================================================================

def amplitude_damping_kraus(p: float) -> list[np.ndarray]:
    """Kraus operators for amplitude damping (T1 energy relaxation).

    K0 = [[1, 0], [0, sqrt(1-p)]]
    K1 = [[0, sqrt(p)], [0, 0]]
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"AmplitudeDamping p must be in [0, 1], got {p}")
    return [
        np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - p)]], dtype=complex),
        np.array([[0.0, np.sqrt(p)], [0.0, 0.0]], dtype=complex),
    ]


def apply_amplitude_damping(p: float, wires: list[int]) -> None:
    if p <= 0.0:
        return
    for w in wires:
        qml.AmplitudeDamping(p, wires=w)


# ===========================================================================
# 3. Phase Damping Channel
# ===========================================================================

def phase_damping_kraus(p: float) -> list[np.ndarray]:
    """Kraus operators for phase damping (pure dephasing, T2 decay).

    K0 = [[1, 0], [0, sqrt(1-p)]]
    K1 = [[0, 0], [0, sqrt(p)]]
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"PhaseDamping p must be in [0, 1], got {p}")
    return [
        np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - p)]], dtype=complex),
        np.array([[0.0, 0.0], [0.0, np.sqrt(p)]], dtype=complex),
    ]


def apply_phase_damping(p: float, wires: list[int]) -> None:
    if p <= 0.0:
        return
    for w in wires:
        qml.PhaseDamping(p, wires=w)


# ===========================================================================
# 4. Bit-Flip Channel
# ===========================================================================

def bit_flip_kraus(p: float) -> list[np.ndarray]:
    """Kraus operators for the bit-flip channel.

    K0 = sqrt(1-p) * I
    K1 = sqrt(p) * X
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"BitFlip p must be in [0, 1], got {p}")
    return [
        np.sqrt(1.0 - p) * I_MAT,
        np.sqrt(p) * X_MAT,
    ]


def apply_bit_flip(p: float, wires: list[int]) -> None:
    if p <= 0.0:
        return
    for w in wires:
        qml.BitFlip(p, wires=w)


# ===========================================================================
# 5. Phase-Flip Channel
# ===========================================================================

def phase_flip_kraus(p: float) -> list[np.ndarray]:
    """Kraus operators for the phase-flip (Z-error) channel.

    K0 = sqrt(1-p) * I
    K1 = sqrt(p) * Z
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"PhaseFlip p must be in [0, 1], got {p}")
    return [
        np.sqrt(1.0 - p) * I_MAT,
        np.sqrt(p) * Z_MAT,
    ]


def apply_phase_flip(p: float, wires: list[int]) -> None:
    if p <= 0.0:
        return
    for w in wires:
        qml.PhaseFlip(p, wires=w)


# ===========================================================================
# 6. Readout Error (SPAM / Measurement Confusion)
# ===========================================================================

class ReadoutErrorModel:
    """Classical readout (SPAM) error model.

    Models confusion matrix:
        [[1-p01,  p10],
         [p01,   1-p10]]

    where p01 = P(read 1 | prepared 0)  (false positive)
          p10 = P(read 0 | prepared 1)  (false negative)

    For symmetric readout error: p01 = p10 = p_readout.

    Not natively implemented as a Kraus channel in PennyLane;
    applied in post-processing by flipping predictions stochastically.
    """

    def __init__(self, p01: float, p10: float | None = None) -> None:
        """
        Parameters
        ----------
        p01 : float  P(read 1 | state 0)
        p10 : float  P(read 0 | state 1), defaults to p01 (symmetric)
        """
        self.p01 = float(p01)
        self.p10 = float(p10) if p10 is not None else float(p01)
        if not (0.0 <= self.p01 <= 1.0 and 0.0 <= self.p10 <= 1.0):
            raise ValueError("Readout error probabilities must be in [0, 1]")

    @property
    def confusion_matrix(self) -> np.ndarray:
        """2×2 confusion matrix M where M[i,j] = P(read i | true j)."""
        return np.array(
            [[1.0 - self.p01, self.p10], [self.p01, 1.0 - self.p10]]
        )

    def apply_to_bitstring(self, bitstring: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply readout error to an array of binary predictions.

        Parameters
        ----------
        bitstring : np.ndarray of int (0/1) of shape (N,)
        rng       : numpy random generator for reproducibility

        Returns
        -------
        np.ndarray of int (0/1) with measurement errors applied
        """
        noisy = bitstring.copy().astype(int)
        for i, b in enumerate(bitstring):
            if b == 0 and rng.random() < self.p01:
                noisy[i] = 1
            elif b == 1 and rng.random() < self.p10:
                noisy[i] = 0
        return noisy

    def apply_to_expvals(self, expvals: np.ndarray) -> np.ndarray:
        """Analytically apply readout error to PauliZ expectation values.

        For PauliZ, <Z> = P(0) - P(1).  After readout error:
        <Z>_noisy = (1 - p01 - p10) * <Z> + (p10 - p01)
        """
        alpha = 1.0 - self.p01 - self.p10
        bias = self.p10 - self.p01
        return alpha * expvals + bias

    def __repr__(self) -> str:
        return f"ReadoutErrorModel(p01={self.p01:.4f}, p10={self.p10:.4f})"


# ===========================================================================
# 7. Combined Noise Channel
# ===========================================================================

def apply_combined_noise(
    p_dep: float,
    p_amp: float,
    p_phase: float,
    wires: list[int],
) -> None:
    """Apply depolarizing + amplitude damping + phase damping in sequence.

    The combined channel approximates a realistic gate error model by composing
    three independently parameterized Kraus channels.

    Parameters
    ----------
    p_dep   : float  Depolarizing probability
    p_amp   : float  Amplitude damping probability
    p_phase : float  Phase damping probability
    wires   : list[int]
    """
    for w in wires:
        if p_dep > 0.0:
            qml.DepolarizingChannel(p_dep, wires=w)
        if p_amp > 0.0:
            qml.AmplitudeDamping(p_amp, wires=w)
        if p_phase > 0.0:
            qml.PhaseDamping(p_phase, wires=w)


def combined_noise_kraus(
    p_dep: float,
    p_amp: float,
    p_phase: float,
) -> list[np.ndarray]:
    """Kraus operators for combined channel (sequential composition).

    Returns the full set of Kraus operators K_i ⊗ K_j ⊗ K_k from the
    product of three channels (4 × 2 × 2 = 16 operators).
    """
    K_dep = depolarizing_kraus(p_dep)
    K_amp = amplitude_damping_kraus(p_amp)
    K_phase = phase_damping_kraus(p_phase)
    combined: list[np.ndarray] = []
    for k3 in K_phase:
        for k2 in K_amp:
            for k1 in K_dep:
                combined.append(k3 @ k2 @ k1)
    return combined


# ===========================================================================
# 8. Thermal Relaxation Channel
# ===========================================================================

def thermal_relaxation_kraus(
    t1: float,
    t2: float,
    gate_time: float,
    excited_state_population: float = 0.0,
) -> list[np.ndarray]:
    """Kraus operators for thermal relaxation using Lindblad model.

    Parameters
    ----------
    t1       : float  T1 relaxation time (μs)
    t2       : float  T2 dephasing time (μs), must satisfy T2 ≤ 2*T1
    gate_time: float  Single-qubit gate duration (μs)
    excited_state_population : float  Thermal population of |1⟩ at equilibrium

    Returns
    -------
    List of Kraus operators (up to 4 for general thermal model)
    """
    if t2 > 2.0 * t1:
        warnings.warn(
            f"T2={t2} > 2*T1={2*t1}: physically invalid; clamping T2 = 2*T1",
            stacklevel=2,
        )
        t2 = 2.0 * t1

    # Probabilities
    p1 = np.exp(-gate_time / t1)      # survival probability (no relaxation)
    exp_t2 = np.exp(-gate_time / t2)  # dephasing factor

    p_reset = 1.0 - p1               # relaxation probability
    p0_eq = 1.0 - excited_state_population
    p1_eq = excited_state_population

    # Kraus operators following Nielsen & Chuang (10.5) generalized thermal model
    # K0: no-jump, K1: decay |1>→|0>, K2: excitation |0>→|1> (thermal)
    K0 = np.array(
        [
            [np.sqrt(1.0 - p_reset * p1_eq), 0.0],
            [0.0, np.sqrt((1.0 - p_reset) * (1.0 - p1_eq))],
        ],
        dtype=complex,
    )
    K0[0, 0] *= exp_t2  # apply dephasing to off-diagonals via K0 modification
    K1 = np.array([[0.0, np.sqrt(p_reset * p0_eq)], [0.0, 0.0]], dtype=complex)
    K2 = np.array([[0.0, 0.0], [np.sqrt(p_reset * p1_eq), 0.0]], dtype=complex)

    return [K0, K1, K2]


def apply_thermal_relaxation(
    t1: float,
    t2: float,
    gate_time: float,
    wires: list[int],
) -> None:
    """Apply thermal relaxation using PennyLane ThermalRelaxationError.

    PennyLane's ThermalRelaxationError takes (pe, tphi, tg, T1) where:
      - pe   = excited state population (thermal equilibrium)
      - tphi = T_phi pure dephasing time  (1/tphi = 1/T2 - 1/(2*T1))
      - tg   = gate time
      - T1   = energy relaxation time
    """
    # Compute T_phi from T1 and T2: 1/T_phi = 1/T2 - 1/(2*T1)
    inv_tphi = 1.0 / t2 - 1.0 / (2.0 * t1)
    if inv_tphi <= 0.0:
        tphi = float("inf")
    else:
        tphi = 1.0 / inv_tphi

    for w in wires:
        qml.ThermalRelaxationError(
            pe=0.0,            # zero-temperature approximation (p1_eq ≈ 0)
            tphi=tphi,
            tg=gate_time,
            T1=t1,
            wires=w,
        )


# ===========================================================================
# 9. Coherent Rotation Error
# ===========================================================================

def coherent_rotation_kraus(epsilon: float, axis: str = "z") -> list[np.ndarray]:
    """Kraus operator for a coherent over-rotation error.

    Models systematic miscalibration: R(theta + epsilon) instead of R(theta).
    The error channel is unitary (single Kraus operator): K = exp(-i * epsilon/2 * sigma).

    Parameters
    ----------
    epsilon : float  Over-rotation angle (radians), typically ≪ 1
    axis    : str    Rotation axis: 'x', 'y', or 'z'
    """
    if axis == "x":
        sigma = X_MAT
    elif axis == "y":
        sigma = Y_MAT
    elif axis == "z":
        sigma = Z_MAT
    else:
        raise ValueError(f"axis must be 'x', 'y', or 'z', got '{axis}'")

    # K = cos(eps/2) * I - i * sin(eps/2) * sigma
    c = np.cos(epsilon / 2.0)
    s = np.sin(epsilon / 2.0)
    K = c * I_MAT - 1j * s * sigma
    return [K]


def apply_coherent_rotation_error(
    epsilon: float,
    wires: list[int],
    axis: str = "z",
) -> None:
    """Apply systematic over-rotation error via PennyLane QubitChannel.

    Parameters
    ----------
    epsilon : float  Over-rotation angle (radians)
    wires   : list[int]
    axis    : str    Rotation axis
    """
    if abs(epsilon) < 1e-10:
        return
    kraus_ops = coherent_rotation_kraus(epsilon, axis)
    for w in wires:
        qml.QubitChannel(kraus_ops, wires=w)


# ===========================================================================
# Trace Preservation Verification
# ===========================================================================

def verify_trace_preservation(kraus_ops: list[np.ndarray], tol: float = 1e-8) -> bool:
    """Verify sum_k K_k† K_k == I (completeness relation).

    Parameters
    ----------
    kraus_ops : list of 2×2 numpy arrays
    tol       : tolerance for allclose check

    Returns
    -------
    bool  True if trace-preserving (quantum channel is valid)
    """
    total = sum(k.conj().T @ k for k in kraus_ops)
    return bool(np.allclose(total, I_MAT, atol=tol))


def verify_density_matrix(rho: np.ndarray, tol: float = 1e-8) -> dict:
    """Check validity of a density matrix.

    Returns dict with keys: hermitian, unit_trace, positive_semidefinite, valid
    """
    is_hermitian = np.allclose(rho, rho.conj().T, atol=tol)
    trace_ok = np.allclose(np.trace(rho), 1.0, atol=tol)
    eigenvalues = np.linalg.eigvalsh(rho)
    psd = bool(np.all(eigenvalues >= -tol))
    return {
        "hermitian": is_hermitian,
        "unit_trace": trace_ok,
        "positive_semidefinite": psd,
        "valid": is_hermitian and trace_ok and psd,
    }


# ===========================================================================
# Central Dispatcher
# ===========================================================================

#: Supported channel names
SUPPORTED_CHANNELS = [
    "depolarizing",
    "amplitude_damping",
    "phase_damping",
    "bit_flip",
    "phase_flip",
    "combined",
]


def apply_noise_channel(
    channel_name: str,
    p: float,
    wires: list[int],
    *,
    p_amp: float = 0.005,
    p_phase: float = 0.005,
) -> None:
    """Central dispatcher for all noise channels.

    Parameters
    ----------
    channel_name : str    One of SUPPORTED_CHANNELS
    p            : float  Primary noise probability (also p_dep for 'combined')
    wires        : list[int]
    p_amp        : float  Used only when channel_name == 'combined'
    p_phase      : float  Used only when channel_name == 'combined'
    """
    if p <= 0.0 and channel_name != "combined":
        return

    if channel_name == "depolarizing":
        apply_depolarizing(p, wires)
    elif channel_name == "amplitude_damping":
        apply_amplitude_damping(p, wires)
    elif channel_name == "phase_damping":
        apply_phase_damping(p, wires)
    elif channel_name == "bit_flip":
        apply_bit_flip(p, wires)
    elif channel_name == "phase_flip":
        apply_phase_flip(p, wires)
    elif channel_name == "combined":
        apply_combined_noise(p, p_amp, p_phase, wires)
    else:
        raise ValueError(
            f"Unknown noise channel '{channel_name}'. "
            f"Supported: {SUPPORTED_CHANNELS}"
        )


def get_kraus_operators(channel_name: str, p: float) -> list[np.ndarray]:
    """Return the Kraus operators for a named channel at probability p."""
    if channel_name == "depolarizing":
        return depolarizing_kraus(p)
    elif channel_name == "amplitude_damping":
        return amplitude_damping_kraus(p)
    elif channel_name == "phase_damping":
        return phase_damping_kraus(p)
    elif channel_name == "bit_flip":
        return bit_flip_kraus(p)
    elif channel_name == "phase_flip":
        return phase_flip_kraus(p)
    else:
        raise ValueError(f"No Kraus operators available for channel '{channel_name}'")


# ===========================================================================
# QNode Factory
# ===========================================================================

def create_noisy_qnode(
    circuit_fn: Callable,
    n_qubits: int,
    channel_name: str = "depolarizing",
    noise_rate: float = 0.0,
    shots: int | None = None,
) -> qml.QNode:
    """Create a mixed-state density matrix QNode with interleaved noise channels.

    Parameters
    ----------
    circuit_fn   : callable  Takes (*args, wires=list[int]) and executes gates
    n_qubits     : int
    channel_name : str       One of SUPPORTED_CHANNELS
    noise_rate   : float     In [0.0, 1.0]
    shots        : int|None  None = exact density matrix; int = finite sampling

    Returns
    -------
    PennyLane QNode on default.mixed
    """
    dev = qml.device("default.mixed", wires=n_qubits, shots=shots)

    @qml.qnode(dev)
    def noisy_qnode(*args, **kwargs):
        wires = list(range(n_qubits))
        circuit_fn(*args, wires=wires, **kwargs)
        apply_noise_channel(channel_name, noise_rate, wires)
        return [qml.expval(qml.PauliZ(w)) for w in wires]

    return noisy_qnode


def verify_zero_noise_equivalence(
    circuit_fn: Callable,
    args: tuple,
    n_qubits: int,
    tol: float = 1e-5,
) -> bool:
    """Verify that p=0 mixed-state QNode matches default.qubit statevector."""
    dev_pure = qml.device("default.qubit", wires=n_qubits)
    dev_mixed = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev_pure)
    def qnode_pure(*a):
        circuit_fn(*a, wires=list(range(n_qubits)))
        return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    @qml.qnode(dev_mixed)
    def qnode_mixed(*a):
        circuit_fn(*a, wires=list(range(n_qubits)))
        return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    pure_res = np.array(qnode_pure(*args))
    mixed_res = np.array(qnode_mixed(*args))

    return bool(np.allclose(pure_res, mixed_res, atol=tol))
