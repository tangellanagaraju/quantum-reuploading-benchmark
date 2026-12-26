"""tests/test_adaptive_controller.py
=================================
Unit tests for Noise-Aware Architecture Controller and Selection Logic.
"""

import pytest
from src.optimization.controller import ArchitectureCandidate, NoiseAwareController
from src.optimization.resource_optimizer import InfeasibleResourceBudgetException, ResourceBudget


def test_candidate_properties():
    # 4 qubits, depth 2, linear entanglement
    cand = ArchitectureCandidate(arch_id="L2_linear", depth=2, entanglement="linear", n_qubits=4)
    assert cand.cnot_gates == (4 - 1) * 2 == 6
    assert cand.rotation_gates == 3 * 4 * 2 == 24
    assert cand.total_gates == 30
    assert cand.circuit_depth == 11  # Exact ASAP DAG depth for 4-qubit linear L=2
    assert cand.circuit_trainable_parameters == 24
    assert cand.readout_parameters == 5
    assert cand.trainable_parameters == 29


def test_controller_noise_adaptive_rules():
    controller = NoiseAwareController()
    # Depth selection
    assert controller.get_noise_adaptive_depth(0.001) == 4
    assert controller.get_noise_adaptive_depth(0.005) == 3
    assert controller.get_noise_adaptive_depth(0.015) == 2
    assert controller.get_noise_adaptive_depth(0.030) == 1

    # Entanglement selection (CNOT pruning at severe noise)
    assert controller.get_noise_adaptive_entanglement(0.005) == "linear"
    assert controller.get_noise_adaptive_entanglement(0.025) == "none"

    # Angle scaling factor
    assert controller.compute_angle_scaling(0.0) == 1.0
    assert controller.compute_angle_scaling(0.02) == pytest.approx(0.99)
    assert controller.compute_angle_scaling(2.0) == 0.10  # clamped to min_val


def test_controller_selection_and_tie_breaking():
    controller = NoiseAwareController()

    cands = [
        ArchitectureCandidate(arch_id="L1_none", depth=1, entanglement="none", n_qubits=4),
        ArchitectureCandidate(arch_id="L2_linear", depth=2, entanglement="linear", n_qubits=4),
        ArchitectureCandidate(arch_id="L4_linear", depth=4, entanglement="linear", n_qubits=4),
    ]

    # Case 1: L2 clearly has lower loss and modest resource penalty
    val_losses = {"L1_none": 0.65, "L2_linear": 0.25, "L4_linear": 0.24}
    best_cand, log = controller.select_architecture(cands, val_losses, p_eff=0.005)
    # Even though L4 is 0.24 and L2 is 0.25, L4 has 12 CNOTs (penalty 0.10) vs 6 CNOTs (penalty 0.05)
    # L2 score is lower, so L2 should win
    assert best_cand.arch_id == "L2_linear"
    assert log["selected_arch_id"] == "L2_linear"


def test_controller_infeasible_budget_raises():
    tight_budget = ResourceBudget(max_cnot_gates=2, max_circuit_depth=5)
    controller = NoiseAwareController(budget=tight_budget)

    cands = [
        ArchitectureCandidate(arch_id="L4_linear", depth=4, entanglement="linear", n_qubits=4),
    ]
    with pytest.raises(InfeasibleResourceBudgetException):
        controller.select_architecture(cands, {"L4_linear": 0.20}, p_eff=0.0)
