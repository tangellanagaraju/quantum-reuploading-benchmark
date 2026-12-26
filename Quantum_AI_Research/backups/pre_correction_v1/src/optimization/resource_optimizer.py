"""src/optimization/resource_optimizer.py
======================================
Resource-Aware Optimization & Multi-Objective Scoring for QNNs
---------------------------------------------------------------
Researcher: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical NNs
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ResourceBudget:
    """Hard constraints and normalization constants for quantum architectures."""
    max_qubits: int = 4
    max_circuit_depth: int = 30
    max_cnot_gates: int = 18
    max_total_gates: int = 80
    max_trainable_parameters: int = 60

    D_max: float = 30.0   # Circuit depth normalization constant
    G_max: float = 18.0   # CNOT gate count normalization constant
    P_max: float = 60.0   # Parameter count normalization constant

    lambda_g: float = 0.15  # Two-qubit gate penalty weight
    lambda_d: float = 0.10  # Circuit depth penalty weight
    lambda_r: float = 0.20  # Noise robustness loss weight


class InfeasibleResourceBudgetException(ValueError):
    """Raised when no candidate architecture satisfies hard resource constraints."""
    pass


def is_architecture_feasible(
    depth: int,
    cnot_gates: int,
    total_gates: int,
    trainable_parameters: int,
    budget: ResourceBudget | None = None,
) -> bool:
    """Verifies whether an architecture configuration respects hard resource constraints."""
    b = budget or ResourceBudget()
    if depth > b.max_circuit_depth:
        return False
    if cnot_gates > b.max_cnot_gates:
        return False
    if total_gates > b.max_total_gates:
        return False
    if trainable_parameters > b.max_trainable_parameters:
        return False
    return True


def compute_normalized_resources(
    depth: int,
    cnot_gates: int,
    trainable_parameters: int,
    budget: ResourceBudget | None = None,
) -> dict[str, float]:
    """Computes scale-invariant normalized resource ratios in [0, 1]."""
    b = budget or ResourceBudget()
    g_norm = min(1.0, float(cnot_gates) / max(1.0, b.G_max))
    d_norm = min(1.0, float(depth) / max(1.0, b.D_max))
    p_norm = min(1.0, float(trainable_parameters) / max(1.0, b.P_max))
    return {
        "G_norm": g_norm,
        "D_norm": d_norm,
        "P_norm": p_norm,
    }


def compute_robustness_loss(
    val_loss_noisy: float,
    val_loss_ideal: float,
    eps: float = 1e-6,
) -> float:
    """Calculates relative performance degradation under environmental noise:
    L_robust = |L_val(p) - L_val(0)| / (L_val(0) + eps)
    """
    return float(abs(val_loss_noisy - val_loss_ideal) / (abs(val_loss_ideal) + eps))


def evaluate_multi_objective_score(
    val_loss: float,
    depth: int,
    cnot_gates: int,
    robustness_loss: float = 0.0,
    budget: ResourceBudget | None = None,
) -> float:
    """Calculates the unified scalar optimization objective:
    J(theta, a) = L_cls + lambda_g * G_norm + lambda_d * D_norm + lambda_r * L_robust
    """
    b = budget or ResourceBudget()
    norm_res = compute_normalized_resources(depth, cnot_gates, 0, b)
    g_norm = norm_res["G_norm"]
    d_norm = norm_res["D_norm"]

    score = val_loss + (b.lambda_g * g_norm) + (b.lambda_d * d_norm) + (b.lambda_r * robustness_loss)
    return float(score)
