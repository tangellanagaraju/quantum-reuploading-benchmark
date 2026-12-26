"""
src/hardware_validation/transpiler.py
=====================================
Hardware-aware Qiskit transpilation and circuit optimization profiler.
"""

from __future__ import annotations

import time

from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap


def transpile_for_hardware(
    circuit: QuantumCircuit,
    basis_gates: list[str] | None = None,
    coupling_map: list[list[int]] | None = None,
    optimization_level: int = 2,
    seed: int = 42,
) -> QuantumCircuit:
    """Transpiles a logical QuantumCircuit for physical hardware target constraints."""
    if basis_gates is None:
        basis_gates = ["rz", "sx", "x", "cx", "id"]
    cmap = CouplingMap(coupling_map) if coupling_map is not None else None
    
    return transpile(
        circuit,
        basis_gates=basis_gates,
        coupling_map=cmap,
        optimization_level=optimization_level,
        seed_transpiler=seed,
    )


def profile_transpilation(
    logical_circuit: QuantumCircuit,
    basis_gates: list[str] | None = None,
    coupling_map: list[list[int]] | None = None,
    optimization_levels: list[int] | None = None,
    seed: int = 42,
) -> list[dict]:
    """Evaluates transpilation metrics across optimization levels."""
    if optimization_levels is None:
        optimization_levels = [0, 1, 2, 3]
        
    results = []
    log_depth = logical_circuit.depth()
    log_ops = dict(logical_circuit.count_ops())
    log_cnot = log_ops.get("cx", 0)
    log_total = sum(log_ops.values())
    
    for opt in optimization_levels:
        t0 = time.perf_counter()
        tc = transpile_for_hardware(
            logical_circuit,
            basis_gates=basis_gates,
            coupling_map=coupling_map,
            optimization_level=opt,
            seed=seed,
        )
        t_elap = time.perf_counter() - t0
        
        ops = dict(tc.count_ops())
        cnot_count = ops.get("cx", 0)
        total_gates = sum(ops.values())
        
        results.append({
            "optimization_level": opt,
            "logical_depth": log_depth,
            "logical_total_gates": log_total,
            "logical_cnot_gates": log_cnot,
            "transpiled_depth": tc.depth(),
            "transpiled_total_gates": total_gates,
            "transpiled_cnot_gates": cnot_count,
            "swap_gates": ops.get("swap", 0),
            "transpilation_time_s": t_elap,
        })
        
    return results
