"""
tests/test_hardware_result_parsing.py
=====================================
Unit tests for calibrated Aer execution, measurement count parsing, and expectation calculation.
"""

import numpy as np
from src.hardware_validation import (
    build_calibrated_noise_model,
    create_qiskit_drq_circuit,
    evaluate_hardware_calibrated_circuit,
)


def test_evaluate_hardware_calibrated_circuit():
    n_qubits = 2
    weights = np.zeros((1, n_qubits, 3))
    # All zero features and zero weights -> state should remain |00> under minimal noise
    qc = create_qiskit_drq_circuit([0.0, 0.0], weights, n_qubits=n_qubits, depth=1, entanglement="none")
    
    noise_model = build_calibrated_noise_model(
        t1_us=100.0,
        t2_us=100.0,
        single_depol_p=0.0001,
        cnot_depol_p=0.001,
        readout_error_p=0.001,
        n_qubits=n_qubits,
    )
    
    res = evaluate_hardware_calibrated_circuit(qc, noise_model=noise_model, shots=512, seed=42)
    assert "counts" in res
    assert "per_qubit_z" in res
    assert len(res["per_qubit_z"]) == 2
    # Since state is mostly |00>, <Z> should be close to +1.0
    assert res["ensemble_expval"] > 0.80
    assert res["predicted_class"] == 0
    assert res["shots"] == 512
