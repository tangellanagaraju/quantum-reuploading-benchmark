"""
src/hardware_validation/hardware_simulator.py
=============================================
Executes transpiled circuits on Qiskit Aer under calibrated hardware noise.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel


def evaluate_hardware_calibrated_circuit(
    circuit: QuantumCircuit,
    noise_model: NoiseModel | None = None,
    shots: int = 1024,
    seed: int = 42,
) -> dict:
    """
    Simulates execution on physical hardware backend using Qiskit Aer with calibrated NoiseModel.
    Returns measurement counts, per-qubit Pauli-Z expectations, and ensemble expectation.
    """
    sim = AerSimulator(noise_model=noise_model, seed_simulator=seed)
    result = sim.run(circuit, shots=shots).result()
    counts = result.get_counts(circuit)
    
    n_qubits = circuit.num_qubits
    # Compute Pauli-Z expectation values: <Z_i> = (P(0) - P(1))
    z_expvals = np.zeros(n_qubits, dtype=float)
    
    for bitstring, count in counts.items():
        # bitstring is space-separated or combined, standard Qiskit format 'q_{n-1}...q_0'
        clean_bits = bitstring.replace(" ", "")
        prob = count / shots
        for i in range(n_qubits):
            # Qiskit indexing: index 0 is least significant bit (rightmost)
            bit = int(clean_bits[-(i + 1)])
            z_val = 1.0 if bit == 0 else -1.0
            z_expvals[i] += z_val * prob
            
    ensemble_expval = float(np.mean(z_expvals))
    pred_label = int(ensemble_expval < 0.0)
    
    return {
        "counts": counts,
        "per_qubit_z": z_expvals.tolist(),
        "ensemble_expval": ensemble_expval,
        "predicted_class": pred_label,
        "shots": shots,
    }
