"""
src/hardware_validation/hardware_simulator.py
=============================================
Executes transpiled circuits on Qiskit Aer under calibrated hardware noise.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Statevector, state_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel


def evaluate_hardware_calibrated_circuit(
    circuit: QuantumCircuit,
    noise_model: NoiseModel | None = None,
    shots: int = 1024,
    seed: int = 42,
    meas_weights: np.ndarray | None = None,
    bias: float = 0.0,
    logit_scale: float = 3.0,
    positive_on_nonnegative_z: bool = False,
) -> dict:
    """
    Simulates execution on Qiskit Aer using assumed representative transmon
    noise parameters (hardware-inspired open-system simulation).

    Returns measurement counts, per-qubit Pauli-Z expectations, weighted ensemble
    expectation, probability, and predicted class aligned with checkpoint conventions.
    """
    sim = AerSimulator(noise_model=noise_model, seed_simulator=seed)
    result = sim.run(circuit, shots=shots).result()
    counts = result.get_counts(circuit)

    n_qubits = circuit.num_qubits
    z_expvals = np.zeros(n_qubits, dtype=float)

    for bitstring, count in counts.items():
        clean_bits = bitstring.replace(" ", "")
        prob = count / shots
        for i in range(n_qubits):
            bit = int(clean_bits[-(i + 1)])
            z_val = 1.0 if bit == 0 else -1.0
            z_expvals[i] += z_val * prob

    if meas_weights is not None:
        mw = np.abs(np.asarray(meas_weights, dtype=float))
        mw = mw / (mw.sum() + 1e-8)
        ensemble_expval = float(np.sum(z_expvals * mw))
    else:
        ensemble_expval = float(np.mean(z_expvals))

    if positive_on_nonnegative_z:
        logit = logit_scale * (ensemble_expval + float(bias))
        prob_class1 = float(1.0 / (1.0 + np.exp(-np.clip(logit, -15.0, 15.0))))
        pred_label = int(prob_class1 >= 0.5)
    else:
        prob_class1 = float(1.0 / (1.0 + np.exp(-np.clip(-logit_scale * (ensemble_expval + float(bias)), -15.0, 15.0))))
        pred_label = int(ensemble_expval < 0.0)

    return {
        "counts": counts,
        "per_qubit_z": z_expvals.tolist(),
        "ensemble_expval": ensemble_expval,
        "prob_class1": prob_class1,
        "predicted_class": pred_label,
        "shots": shots,
    }


def compute_circuit_state_fidelity(
    circuit: QuantumCircuit,
    noise_model: NoiseModel | None = None,
) -> float:
    """Compute exact quantum state fidelity Tr(sqrt(sqrt(rho_ideal) rho_noisy sqrt(rho_ideal)))^2
    between ideal statevector and noisy Aer density matrix simulation.
    """
    qc_clean = circuit.remove_final_measurements(inplace=False)
    sv_ideal = Statevector.from_instruction(qc_clean)
    if noise_model is None:
        return 1.0

    qc_dm = qc_clean.copy()
    qc_dm.save_density_matrix()
    sim_dm = AerSimulator(method="density_matrix", noise_model=noise_model)
    res_dm = sim_dm.run(qc_dm).result()
    rho_noisy = DensityMatrix(res_dm.data(0)["density_matrix"])
    return float(np.real(state_fidelity(sv_ideal, rho_noisy)))
