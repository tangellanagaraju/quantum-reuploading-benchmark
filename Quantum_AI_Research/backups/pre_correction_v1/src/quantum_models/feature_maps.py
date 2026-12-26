"""
src/quantum_models/feature_maps.py
==================================
Quantum Feature Maps & Encodings for NISQ QML
Author: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

Implements:
1. Angle Encoding (RX, RY, RZ)
2. Basis Encoding
3. Amplitude Encoding
4. Phase Encoding
5. Z Feature Map (Hadamard + Single-qubit phase rotations)
6. ZZ Feature Map (Hadamard + Entangling ZZ interactions)
7. Repeated Data Encoding (Data Re-Uploading block)

Each feature map provides mathematical formulations, gate accounting,
qubit requirements, circuit depth, and noise sensitivity analysis.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pennylane as qml


def angle_embedding_circuit(x: np.ndarray, wires: list[int], rotation: str = "Y") -> None:
    """Angle Encoding: Encodes classical features x_i as rotation angles on individual qubits.

    Math: |psi(x)> = bigotimes_{i=1}^n R_{rot}(x_i) |0>
    - Required qubits: n = d (number of features)
    - Gate count: d single-qubit rotations
    - Circuit depth: 1
    - CNOT count: 0
    - State prep cost: O(1) depth
    - Noise sensitivity: Low (no two-qubit entangling gates)
    """
    for i, w in enumerate(wires):
        val = float(x[i % len(x)])
        if rotation == "X":
            qml.RX(val, wires=w)
        elif rotation == "Z":
            qml.RZ(val, wires=w)
        else:
            qml.RY(val, wires=w)


def basis_embedding_circuit(x: np.ndarray, wires: list[int]) -> None:
    """Basis Encoding: Maps binary bitstrings x in {0, 1}^n directly to computational basis states |x>.

    Math: |psi(x)> = |x_1 x_2 ... x_n>
    - Required qubits: n = d bits
    - Gate count: sum(x_i) Pauli-X gates
    - Circuit depth: 1
    - CNOT count: 0
    - State prep cost: O(1)
    - Limitations: Requires strictly binary inputs; inefficient for continuous features
    """
    for i, w in enumerate(wires):
        bit = int(round(float(x[i % len(x)]))) % 2
        if bit == 1:
            qml.PauliX(wires=w)


def amplitude_embedding_circuit(x: np.ndarray, wires: list[int], pad_with: float = 0.0) -> None:
    """Amplitude Encoding: Encodes 2^n continuous features into the statevector amplitudes of n qubits.

    Math: |psi(x)> = sum_{i=0}^{2^n - 1} x_i |i>, where sum |x_i|^2 = 1
    - Required qubits: n = ceil(log2(d))
    - Gate count: Exponential in n without state-prep approximations O(2^n)
    - Circuit depth: O(2^n / n)
    - State prep cost: High on NISQ hardware
    - Noise sensitivity: Extreme (accumulates multi-qubit gate errors)
    """
    dim = 2 ** len(wires)
    features = np.zeros(dim, dtype=float)
    m = min(len(x), dim)
    features[:m] = x[:m]
    norm = np.linalg.norm(features)
    if norm < 1e-12:
        features[0] = 1.0
    else:
        features = features / norm
    qml.AmplitudeEmbedding(features=features, wires=wires, pad_with=pad_with, normalize=True)


def phase_embedding_circuit(x: np.ndarray, wires: list[int]) -> None:
    """Phase Encoding: Maps features to relative quantum phases in superposition.

    Math: |psi(x)> = (1 / sqrt(2^n)) sum_{k=0}^{2^n-1} exp(i phi_k(x)) |k>
    - Required qubits: n = d
    - Gate count: n Hadamards + n PhaseShift / RZ gates
    - Circuit depth: 2
    - CNOT count: 0
    - Noise sensitivity: Moderate (sensitive to pure dephasing T2 noise)
    """
    for w in wires:
        qml.Hadamard(wires=w)
    for i, w in enumerate(wires):
        val = float(x[i % len(x)])
        qml.PhaseShift(val, wires=w)


def z_feature_map_circuit(x: np.ndarray, wires: list[int], reps: int = 1) -> None:
    """Z Feature Map: Hadamard transform followed by single-qubit Z rotations.

    Math: U_Z(x) = prod_{r=1}^{reps} [ prod_{i} R_z(2 x_i) prod_i H_i ]
    - Required qubits: n = d
    - Gate count: reps * 2n gates
    - Circuit depth: reps * 2
    - CNOT count: 0
    """
    for _ in range(reps):
        for w in wires:
            qml.Hadamard(wires=w)
        for i, w in enumerate(wires):
            val = float(x[i % len(x)])
            qml.RZ(2.0 * val, wires=w)


def zz_feature_map_circuit(x: np.ndarray, wires: list[int], reps: int = 1) -> None:
    r"""ZZ Feature Map (Havlíček et al., 2019):
    Entangling feature map implementing non-linear 2-body interactions.

    Math: U_{ZZ}(x) = prod_{r=1}^{reps} [ prod_{j < k} exp(-i (pi - x_j)(pi - x_k) Z_j Z_k) prod_i R_z(2 x_i) H^{\otimes n} ]
    - Required qubits: n = d
    - Gate count: reps * (n + n + 2 * (n*(n-1)/2))
    - CNOT count: reps * n*(n-1)
    - Circuit depth: O(n * reps)
    - Expressibility: High (creates non-classically simulable entangled states for certain distributions)
    - Noise sensitivity: High (dense CNOT entangling gates accumulate error rapidly)
    """
    n = len(wires)
    for _ in range(reps):
        for w in wires:
            qml.Hadamard(wires=w)
        for i, w in enumerate(wires):
            val = float(x[i % len(x)])
            qml.RZ(2.0 * val, wires=w)
        # Entangling pairwise ZZ interactions
        for j in range(n):
            for k in range(j + 1, n):
                val_jk = (np.pi - float(x[j % len(x)])) * (np.pi - float(x[k % len(x)]))
                qml.CNOT(wires=[wires[j], wires[k]])
                qml.RZ(2.0 * val_jk, wires=wires[k])
                qml.CNOT(wires=[wires[j], wires[k]])


def data_reuploading_block(
    x: np.ndarray,
    weights: np.ndarray,
    wires: list[int],
    entanglement: str = "linear",
) -> None:
    """Data Re-Uploading Block (Pérez-Salinas et al., 2020):
    Injects data x interleaved with trainable rotation parameters.

    Math: U(x, theta) = prod_i [ RZ(theta_{i,2}) RY(x_i + theta_{i,1}) RX(x_i + theta_{i,0}) ] U_ent
    - Required qubits: n = min(d, n_qubits)
    - Trainable params per block: 3 * n
    - Gate count per block: 3n single-qubit rotations + entangling CNOTs
    - CNOT count: n - 1 (linear), n (circular), 0 (none)
    - Expressibility: Maximized via universal trigonometric polynomial approximation
    """
    n = len(wires)
    for i, w in enumerate(wires):
        xi = float(x[i % len(x)])
        qml.RX(xi + float(weights[i, 0]), wires=w)
        qml.RY(xi + float(weights[i, 1]), wires=w)
        qml.RZ(float(weights[i, 2]), wires=w)

    if entanglement == "linear" and n > 1:
        for i in range(n - 1):
            qml.CNOT(wires=[wires[i], wires[i + 1]])
    elif entanglement == "circular" and n > 1:
        for i in range(n):
            qml.CNOT(wires=[wires[i], wires[(i + 1) % n]])


def get_feature_map_resource_profile(
    feature_map_type: str,
    n_features: int,
    n_qubits: int,
    reps: int = 1,
) -> dict[str, Any]:
    """Computes exact analytical circuit resources for each quantum feature map."""
    n = n_qubits
    d = n_features

    if feature_map_type == "angle":
        return {
            "name": "Angle Encoding",
            "qubits": n,
            "single_qubit_gates": n,
            "cnot_gates": 0,
            "total_gates": n,
            "depth": 1,
            "noise_sensitivity": "Low",
            "state_prep_complexity": "O(1)",
        }
    elif feature_map_type == "basis":
        return {
            "name": "Basis Encoding",
            "qubits": n,
            "single_qubit_gates": n,
            "cnot_gates": 0,
            "total_gates": n,
            "depth": 1,
            "noise_sensitivity": "Low",
            "state_prep_complexity": "O(1)",
        }
    elif feature_map_type == "amplitude":
        return {
            "name": "Amplitude Encoding",
            "qubits": int(np.ceil(np.log2(max(d, 2)))),
            "single_qubit_gates": 2 ** n - 1,
            "cnot_gates": 2 ** n - 2,
            "total_gates": 2 * (2 ** n) - 3,
            "depth": 2 ** n,
            "noise_sensitivity": "Extreme",
            "state_prep_complexity": "O(2^n)",
        }
    elif feature_map_type == "phase":
        return {
            "name": "Phase Encoding",
            "qubits": n,
            "single_qubit_gates": 2 * n,
            "cnot_gates": 0,
            "total_gates": 2 * n,
            "depth": 2,
            "noise_sensitivity": "Moderate",
            "state_prep_complexity": "O(1)",
        }
    elif feature_map_type == "z_feature_map":
        return {
            "name": "Z Feature Map",
            "qubits": n,
            "single_qubit_gates": 2 * n * reps,
            "cnot_gates": 0,
            "total_gates": 2 * n * reps,
            "depth": 2 * reps,
            "noise_sensitivity": "Moderate",
            "state_prep_complexity": "O(reps)",
        }
    elif feature_map_type == "zz_feature_map":
        pairs = n * (n - 1) // 2
        cnots = 2 * pairs * reps
        singles = (2 * n + pairs) * reps
        return {
            "name": "ZZ Feature Map",
            "qubits": n,
            "single_qubit_gates": singles,
            "cnot_gates": cnots,
            "total_gates": singles + cnots,
            "depth": reps * (2 + 3 * (n - 1)),
            "noise_sensitivity": "High",
            "state_prep_complexity": "O(n^2 * reps)",
        }
    elif feature_map_type == "data_reuploading":
        cnots = (n - 1) * reps
        singles = 3 * n * reps
        return {
            "name": "Data Re-Uploading",
            "qubits": n,
            "single_qubit_gates": singles,
            "cnot_gates": cnots,
            "total_gates": singles + cnots,
            "depth": reps * 4,
            "noise_sensitivity": "Moderate",
            "state_prep_complexity": "O(reps)",
        }
    else:
        raise ValueError(f"Unknown feature map type: {feature_map_type}")
