"""
src/hardware_validation/circuit_converter.py
============================================
Converts Data Re-Uploading QNN layers into parameterized Qiskit QuantumCircuit instances.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit


def create_qiskit_drq_circuit(
    features: list[float] | np.ndarray,
    weights: np.ndarray,
    n_qubits: int = 4,
    depth: int = 2,
    entanglement: str = "linear",
    alpha: float = 1.0,
) -> QuantumCircuit:
    """
    Constructs a Qiskit QuantumCircuit for Data Re-Uploading.
    Each layer has:
      - Arbitrary single-qubit rotations: RX(alpha*x + w0), RY(alpha*x + w1), RZ(w2)
      - Entangling CNOT gates if entanglement == 'linear' and n_qubits > 1.
    """
    qc = QuantumCircuit(n_qubits, n_qubits)
    x = np.asarray(features, dtype=float)
    
    for layer in range(depth):
        for i in range(n_qubits):
            xi = float(x[i % len(x)]) * alpha
            w0 = float(weights[layer, i, 0])
            w1 = float(weights[layer, i, 1])
            w2 = float(weights[layer, i, 2])
            qc.rx(xi + w0, i)
            qc.ry(xi + w1, i)
            qc.rz(w2, i)
            
        if entanglement == "linear" and n_qubits > 1:
            for i in range(n_qubits - 1):
                qc.cx(i, i + 1)
        elif entanglement == "circular" and n_qubits > 1:
            for i in range(n_qubits):
                qc.cx(i, (i + 1) % n_qubits)
        elif entanglement != "none":
            raise ValueError(f"Unsupported entanglement '{entanglement}'.")
                
    # Measure all qubits into classical registers
    qc.measure(range(n_qubits), range(n_qubits))
    return qc
