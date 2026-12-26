"""
tests/test_resource_optimization.py
=====================================
Phase 7 — Resource-Aware Optimization Tests
Author: Tangella Nagaraju

Tests the multi-objective scoring formula:
  J(theta, a) = L_cls + lambda_g * G_norm + lambda_d * D_norm + lambda_r * L_robust
"""

from __future__ import annotations

from src.optimization.resource_optimizer import (
    ResourceBudget,
    compute_robustness_loss,
    evaluate_multi_objective_score,
    is_architecture_feasible,
)

# ===========================================================================
# ResourceBudget Tests
# ===========================================================================


def test_resource_budget_default_values():
    """Default budget must have positive D_max, G_max, P_max."""
    budget = ResourceBudget()
    assert budget.D_max > 0
    assert budget.G_max > 0
    assert budget.P_max > 0
    assert budget.lambda_g >= 0
    assert budget.lambda_d >= 0
    assert budget.lambda_r >= 0


def test_resource_budget_custom_values():
    """Custom budget stores values correctly."""
    budget = ResourceBudget(
        max_circuit_depth=15, max_cnot_gates=12, max_trainable_parameters=40,
        D_max=15.0, G_max=12.0, P_max=40.0
    )
    assert budget.max_circuit_depth == 15
    assert budget.max_cnot_gates == 12
    assert budget.max_trainable_parameters == 40


def test_resource_budget_lambda_custom():
    """Custom penalty coefficients are stored."""
    budget = ResourceBudget(lambda_g=0.30, lambda_d=0.25, lambda_r=0.40)
    assert abs(budget.lambda_g - 0.30) < 1e-10
    assert abs(budget.lambda_d - 0.25) < 1e-10
    assert abs(budget.lambda_r - 0.40) < 1e-10


# ===========================================================================
# Feasibility Tests
# ===========================================================================


def test_feasible_architecture_passes():
    """Architecture within budget is feasible."""
    budget = ResourceBudget(
        max_circuit_depth=4, max_cnot_gates=12, max_trainable_parameters=48,
        max_total_gates=80
    )
    assert is_architecture_feasible(
        depth=2, cnot_gates=6, total_gates=30, trainable_parameters=24, budget=budget
    )


def test_infeasible_depth():
    """Architecture exceeding max_circuit_depth is infeasible."""
    budget = ResourceBudget(max_circuit_depth=2, max_cnot_gates=100, max_trainable_parameters=1000)
    assert not is_architecture_feasible(
        depth=5, cnot_gates=6, total_gates=30, trainable_parameters=24, budget=budget
    )


def test_infeasible_cnot_count():
    """Architecture exceeding max_cnot_gates is infeasible."""
    budget = ResourceBudget(max_circuit_depth=100, max_cnot_gates=4, max_trainable_parameters=1000)
    assert not is_architecture_feasible(
        depth=2, cnot_gates=10, total_gates=30, trainable_parameters=24, budget=budget
    )


def test_infeasible_params():
    """Architecture exceeding max_trainable_parameters is infeasible."""
    budget = ResourceBudget(max_circuit_depth=100, max_cnot_gates=100, max_trainable_parameters=10)
    assert not is_architecture_feasible(
        depth=2, cnot_gates=6, total_gates=30, trainable_parameters=48, budget=budget
    )


def test_boundary_values_feasible():
    """Architecture exactly at budget boundaries is feasible."""
    budget = ResourceBudget(
        max_circuit_depth=4, max_cnot_gates=12, max_trainable_parameters=48,
        max_total_gates=80
    )
    # L=4, n_qubits=4: total_gates=60, cnot_gates=12, params=48
    assert is_architecture_feasible(
        depth=4, cnot_gates=12, total_gates=60, trainable_parameters=48, budget=budget
    )


# ===========================================================================
# Multi-Objective Score Tests
# ===========================================================================


def test_score_increases_with_val_loss():
    """Higher validation loss must yield higher multi-objective score."""
    s_low = evaluate_multi_objective_score(val_loss=0.3, depth=2, cnot_gates=6, robustness_loss=0.1)
    s_high = evaluate_multi_objective_score(val_loss=0.7, depth=2, cnot_gates=6, robustness_loss=0.1)
    assert s_high > s_low, "Higher val_loss must yield higher score"


def test_score_increases_with_lambda_g():
    """Larger lambda_g must penalize gate count more heavily."""
    b_small = ResourceBudget(lambda_g=0.01, lambda_d=0.0, lambda_r=0.0)
    b_large = ResourceBudget(lambda_g=0.50, lambda_d=0.0, lambda_r=0.0)
    s_small = evaluate_multi_objective_score(val_loss=0.5, depth=2, cnot_gates=10, robustness_loss=0.0, budget=b_small)
    s_large = evaluate_multi_objective_score(val_loss=0.5, depth=2, cnot_gates=10, robustness_loss=0.0, budget=b_large)
    assert s_large >= s_small


def test_score_zero_penalties():
    """With all penalty coefficients zero, score equals val_loss."""
    b = ResourceBudget(lambda_g=0.0, lambda_d=0.0, lambda_r=0.0)
    s = evaluate_multi_objective_score(val_loss=0.42, depth=10, cnot_gates=20, robustness_loss=99.0, budget=b)
    assert abs(s - 0.42) < 1e-10, f"Score with zero penalties should equal val_loss, got {s}"


def test_score_non_negative():
    """Score must be non-negative for valid inputs."""
    s = evaluate_multi_objective_score(val_loss=0.1, depth=2, cnot_gates=6, robustness_loss=0.05)
    assert s >= 0.0


def test_score_increases_with_robustness():
    """Higher robustness_loss with lambda_r > 0 must increase score."""
    b = ResourceBudget(lambda_g=0.0, lambda_d=0.0, lambda_r=0.20)
    s_low = evaluate_multi_objective_score(val_loss=0.5, depth=2, cnot_gates=6, robustness_loss=0.0, budget=b)
    s_high = evaluate_multi_objective_score(val_loss=0.5, depth=2, cnot_gates=6, robustness_loss=0.5, budget=b)
    assert s_high > s_low


# ===========================================================================
# Robustness Loss Tests
# ===========================================================================


def test_robustness_loss_zero_when_no_change():
    """When noisy and ideal loss are equal, robustness loss is 0."""
    r = compute_robustness_loss(val_loss_noisy=0.3, val_loss_ideal=0.3)
    assert r == 0.0


def test_robustness_loss_positive_on_degradation():
    """Degraded noisy performance must yield positive robustness loss."""
    r = compute_robustness_loss(val_loss_noisy=0.5, val_loss_ideal=0.3)
    assert r > 0.0


def test_robustness_loss_non_negative():
    """Robustness loss must always be non-negative."""
    for vn, vi in [(0.5, 0.3), (0.3, 0.3), (0.3, 0.5)]:
        assert compute_robustness_loss(vn, vi) >= 0.0
