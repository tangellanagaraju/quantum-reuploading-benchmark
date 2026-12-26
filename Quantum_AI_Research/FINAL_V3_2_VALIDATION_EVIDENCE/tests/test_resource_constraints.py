"""tests/test_resource_constraints.py
===================================
Unit tests for Resource-Aware Optimization and Constraint Enforcement.
"""

import pytest
from src.optimization.resource_optimizer import (
    ResourceBudget,
    compute_normalized_resources,
    compute_robustness_loss,
    evaluate_multi_objective_score,
    is_architecture_feasible,
)


def test_resource_budget_defaults():
    b = ResourceBudget()
    assert b.max_qubits == 4
    assert b.max_circuit_depth == 30
    assert b.max_cnot_gates == 18
    assert b.lambda_g == 0.15
    assert b.lambda_d == 0.10
    assert b.lambda_r == 0.20


def test_is_architecture_feasible():
    b = ResourceBudget(max_circuit_depth=20, max_cnot_gates=10)
    assert is_architecture_feasible(depth=15, cnot_gates=8, total_gates=40, trainable_parameters=30, budget=b)
    assert not is_architecture_feasible(depth=25, cnot_gates=8, total_gates=40, trainable_parameters=30, budget=b)
    assert not is_architecture_feasible(depth=15, cnot_gates=12, total_gates=40, trainable_parameters=30, budget=b)


def test_compute_normalized_resources():
    b = ResourceBudget(D_max=30.0, G_max=15.0, P_max=50.0)
    norm = compute_normalized_resources(depth=15, cnot_gates=15, trainable_parameters=25, budget=b)
    assert norm["D_norm"] == pytest.approx(0.5)
    assert norm["G_norm"] == pytest.approx(1.0)
    assert norm["P_norm"] == pytest.approx(0.5)


def test_compute_robustness_loss():
    # Ideal = 0.40, Noisy = 0.50 -> diff = 0.10, relative = 0.10 / 0.40 = 0.25
    r_loss = compute_robustness_loss(val_loss_noisy=0.50, val_loss_ideal=0.40)
    assert r_loss == pytest.approx(0.25, abs=1e-3)

    # Identical losses -> zero robustness loss
    r_zero = compute_robustness_loss(val_loss_noisy=0.40, val_loss_ideal=0.40)
    assert r_zero == pytest.approx(0.0, abs=1e-5)


def test_evaluate_multi_objective_score():
    b = ResourceBudget(
        D_max=20.0,
        G_max=10.0,
        lambda_g=0.20,
        lambda_d=0.10,
        lambda_r=0.30,
    )
    # val_loss = 0.30
    # G_norm = 5 / 10 = 0.5 -> penalty = 0.20 * 0.5 = 0.10
    # D_norm = 10 / 20 = 0.5 -> penalty = 0.10 * 0.5 = 0.05
    # robustness = 0.10 -> penalty = 0.30 * 0.10 = 0.03
    # Total = 0.30 + 0.10 + 0.05 + 0.03 = 0.48
    score = evaluate_multi_objective_score(
        val_loss=0.30,
        depth=10,
        cnot_gates=5,
        robustness_loss=0.10,
        budget=b,
    )
    assert score == pytest.approx(0.48, abs=1e-4)
