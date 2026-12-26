"""
tests/test_hardware_circuit_conversion.py
=========================================
Unit tests for Qiskit circuit conversion from DRQ parameters.
"""

import numpy as np
from src.hardware_validation import create_qiskit_drq_circuit


def test_create_qiskit_drq_circuit_structure():
    n_qubits = 4
    depth = 2
    features = [0.1, 0.2, 0.3, 0.4]
    weights = np.zeros((depth, n_qubits, 3))
    
    qc = create_qiskit_drq_circuit(
        features=features,
        weights=weights,
        n_qubits=n_qubits,
        depth=depth,
        entanglement="linear",
        alpha=1.0,
    )
    
    assert qc.num_qubits == 4
    assert qc.num_clbits == 4
    ops = dict(qc.count_ops())
    # 2 layers * 4 qubits = 8 RX, 8 RY, 8 RZ
    assert ops.get("rx") == 8
    assert ops.get("ry") == 8
    assert ops.get("rz") == 8
    # 2 layers * 3 CNOTs = 6 CX
    assert ops.get("cx") == 6
    assert ops.get("measure") == 4


def test_create_qiskit_drq_circuit_decoupled():
    n_qubits = 4
    depth = 2
    features = [0.5, 0.5, 0.5, 0.5]
    weights = np.zeros((depth, n_qubits, 3))
    
    qc = create_qiskit_drq_circuit(
        features=features,
        weights=weights,
        n_qubits=n_qubits,
        depth=depth,
        entanglement="none",
        alpha=0.9,
    )
    
    ops = dict(qc.count_ops())
    assert ops.get("cx", 0) == 0
