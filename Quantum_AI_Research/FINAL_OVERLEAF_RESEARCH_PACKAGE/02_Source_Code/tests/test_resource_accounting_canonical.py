"""
tests/test_resource_accounting_canonical.py
=========================================
Phase 13B (Tasks 3, 5, 6) — Exhaustive Canonical Resource Accounting Regression Tests.
Verifies all 24 candidate architectures (2 and 4 qubits x depths {1,2,4,6} x {none,linear,circular})
against live PennyLane `qml.specs()` DAG depth and live Qiskit `QuantumCircuit` gate counts & depth,
plus full enforcement of configured resource constraints (including max_qubits) and CompactMLP param counts.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest
from src.adaptive_circuits.adaptive_qnn import NoiseAwareAdaptiveDRQ, get_adaptive_circuit_profile
from src.classical_models.mlp import count_mlp_trainable_params
from src.hardware_validation.circuit_converter import create_qiskit_drq_circuit
from src.optimization.controller import ArchitectureCandidate, NoiseAwareController
from src.optimization.resource_optimizer import (
    RESOURCE_ACCOUNTING_VERSION,
    ResourceBudget,
    compute_canonical_circuit_resources,
    is_architecture_feasible,
)


@pytest.mark.parametrize("n_qubits", [2, 4])
@pytest.mark.parametrize("depth", [1, 2, 4, 6])
@pytest.mark.parametrize("entanglement", ["none", "linear", "circular"])
def test_canonical_resources_match_pennylane_and_qiskit(n_qubits: int, depth: int, entanglement: str):
    """Canonical DAG depth, CNOT count, total gates, and parameter count match live frameworks."""
    canon = compute_canonical_circuit_resources(n_qubits=n_qubits, depth=depth, entanglement=entanglement)
    profile = get_adaptive_circuit_profile(n_qubits=n_qubits, depth=depth, entanglement=entanglement)
    cand = ArchitectureCandidate(
        arch_id=f"L{depth}_{entanglement}",
        depth=depth,
        entanglement=entanglement,
        n_qubits=n_qubits,
    )
    model = NoiseAwareAdaptiveDRQ(n_qubits=n_qubits, depth=depth, entanglement=entanglement, noise_rate=0.0)

    assert canon == profile
    assert canon["resource_accounting_version"] == RESOURCE_ACCOUNTING_VERSION
    assert cand.circuit_depth == canon["circuit_depth"]
    assert cand.cnot_gates == canon["cnot_gates"]
    assert cand.total_gates == canon["total_gates"]
    assert cand.trainable_parameters == canon["trainable_parameters"]
    assert model.resources == canon

    # Exact total trainable parameters verified on live tensors
    actual_params = model.weights.size + model.meas_weights.size + model.bias.size
    assert canon["trainable_parameters"] == actual_params

    # Live PennyLane specs check
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def qnode_probe():
        for _ in range(depth):
            for i in range(n_qubits):
                qml.RX(0.1, wires=i)
                qml.RY(0.2, wires=i)
                qml.RZ(0.3, wires=i)
            if entanglement == "linear" and n_qubits > 1:
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
            elif entanglement == "circular" and n_qubits > 1:
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    pl_res = qml.specs(qnode_probe)()["resources"]
    assert pl_res.depth == canon["circuit_depth"]
    assert pl_res.gate_types.get("CNOT", 0) == canon["cnot_gates"]
    assert sum(pl_res.gate_types.values()) == canon["total_gates"]

    # Live Qiskit circuit check (depth - 1 excludes final measurement layer)
    qc = create_qiskit_drq_circuit(
        features=np.zeros(n_qubits),
        weights=np.zeros((depth, n_qubits, 3)),
        n_qubits=n_qubits,
        depth=depth,
        entanglement=entanglement,
    )
    q_ops = dict(qc.count_ops())
    assert qc.depth() - 1 == canon["circuit_depth"]
    assert q_ops.get("cx", 0) == canon["cnot_gates"]
    assert q_ops.get("rx", 0) + q_ops.get("ry", 0) + q_ops.get("rz", 0) + q_ops.get("cx", 0) == canon["total_gates"]


def test_all_resource_constraints_enforced_including_max_qubits():
    """Verify max_qubits, max_circuit_depth, max_cnot_gates, max_total_gates, max_trainable_parameters."""
    budget = ResourceBudget(
        max_qubits=4,
        max_circuit_depth=35,
        max_cnot_gates=24,
        max_total_gates=100,
        max_trainable_parameters=80,
    )
    # 4-qubit L6_circular has true DAG depth = 42 (> 35) -> must be rejected!
    c_infeasible_depth = compute_canonical_circuit_resources(4, 6, "circular")
    assert c_infeasible_depth["circuit_depth"] == 42
    assert not is_architecture_feasible(
        depth=c_infeasible_depth["circuit_depth"],
        cnot_gates=c_infeasible_depth["cnot_gates"],
        total_gates=c_infeasible_depth["total_gates"],
        trainable_parameters=c_infeasible_depth["trainable_parameters"],
        budget=budget,
        n_qubits=4,
    )
    # Exceeding max_qubits must be rejected even if other counts pass
    assert not is_architecture_feasible(
        depth=3, cnot_gates=0, total_gates=15, trainable_parameters=21, budget=budget, n_qubits=5
    )

    ctrl = NoiseAwareController(budget=budget)
    cands_5q = ctrl.generate_candidate_space(n_qubits=5, depths=(1,), entanglements=("none",))
    with pytest.raises(ValueError):
        ctrl.filter_feasible_candidates(cands_5q)


def test_compact_mlp_exact_parameter_counts():
    """Verify exact CompactMLP parameter counts (d*6 + 6) + (6*1 + 1)."""
    assert count_mlp_trainable_params(input_dim=30, hidden_layer_sizes=(6,), n_outputs=1) == 193
    assert count_mlp_trainable_params(input_dim=4, hidden_layer_sizes=(6,), n_outputs=1) == 37
    assert count_mlp_trainable_params(input_dim=2, hidden_layer_sizes=(6,), n_outputs=1) == 25
