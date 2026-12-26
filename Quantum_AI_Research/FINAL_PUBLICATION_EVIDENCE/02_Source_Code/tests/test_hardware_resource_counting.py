"""
tests/test_hardware_resource_counting.py
========================================
Unit tests for circuit transpilation profiling and hardware resource counting.
"""

import numpy as np
from src.hardware_validation import create_qiskit_drq_circuit, profile_transpilation


def test_profile_transpilation():
    n_qubits = 4
    depth = 2
    weights = np.zeros((depth, n_qubits, 3))
    qc = create_qiskit_drq_circuit([0.1, 0.2, 0.3, 0.4], weights, n_qubits=n_qubits, depth=depth, entanglement="linear")
    
    basis_gates = ["rz", "sx", "x", "cx", "id"]
    coupling_map = [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]]
    
    profiles = profile_transpilation(qc, basis_gates=basis_gates, coupling_map=coupling_map, optimization_levels=[0, 2])
    assert len(profiles) == 2
    
    # Opt level 2 should maintain or reduce gate count relative to opt level 0
    p0 = next(p for p in profiles if p["optimization_level"] == 0)
    p2 = next(p for p in profiles if p["optimization_level"] == 2)
    assert p2["transpiled_total_gates"] <= p0["transpiled_total_gates"]
    assert p2["transpiled_depth"] <= p0["transpiled_depth"]
    assert p2["swap_gates"] == 0  # Linear on nearest-neighbor needs zero SWAPs
