"""
src/hardware_validation/noise_model_builder.py
=============================================
Builds a realistic Qiskit Aer NoiseModel calibrated to IBM transmon processor parameters.
"""

from __future__ import annotations

from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, thermal_relaxation_error


def build_calibrated_noise_model(
    t1_us: float = 50.0,
    t2_us: float = 70.0,
    single_gate_ns: float = 35.0,
    cnot_gate_ns: float = 300.0,
    single_depol_p: float = 0.0005,
    cnot_depol_p: float = 0.0100,
    readout_error_p: float = 0.0150,
    n_qubits: int = 4,
) -> NoiseModel:
    """Constructs a comprehensive open-system NoiseModel matching IBM Eagle r3 specifications."""
    noise_model = NoiseModel()
    
    # 1. Thermal relaxation errors (convert to nanoseconds)
    t1_ns = t1_us * 1e3
    t2_ns = min(t2_us * 1e3, 2 * t1_ns)
    
    thermal_single = thermal_relaxation_error(t1_ns, t2_ns, single_gate_ns)
    thermal_cnot = thermal_relaxation_error(t1_ns, t2_ns, cnot_gate_ns).tensor(
        thermal_relaxation_error(t1_ns, t2_ns, cnot_gate_ns)
    )
    
    # 2. Depolarizing gate errors
    depol_single = depolarizing_error(single_depol_p, 1)
    depol_cnot = depolarizing_error(cnot_depol_p, 2)
    
    # Combine thermal + depol
    combined_single = thermal_single.compose(depol_single)
    combined_cnot = thermal_cnot.compose(depol_cnot)
    
    noise_model.add_all_qubit_quantum_error(combined_single, ["rx", "ry", "rz", "sx", "x"])
    noise_model.add_all_qubit_quantum_error(combined_cnot, ["cx"])
    
    # 3. Readout errors (SPAM matrix)
    ro_matrix = [
        [1.0 - readout_error_p, readout_error_p],
        [readout_error_p, 1.0 - readout_error_p],
    ]
    ro_error = ReadoutError(ro_matrix)
    for q in range(n_qubits):
        noise_model.add_readout_error(ro_error, [q])
        
    return noise_model
