"""src/optimization/resource_optimizer.py
======================================
Resource-Aware Optimization & Multi-Objective Scoring for QNNs
---------------------------------------------------------------
Researcher: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical NNs
"""

from __future__ import annotations

from dataclasses import dataclass

RESOURCE_ACCOUNTING_VERSION = "v2.0-canonical-dag"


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


def compute_dag_circuit_depth(
    n_qubits: int,
    depth: int,
    entanglement: str,
) -> int:
    """Computes exact ASAP DAG logical gate depth matching PennyLane/Qiskit."""
    if n_qubits < 1:
        raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    if entanglement not in ("none", "linear", "circular"):
        raise ValueError(f"Unsupported entanglement '{entanglement}'.")

    wire_t = [0] * n_qubits
    for _ in range(depth):
        # Single-qubit RX, RY, RZ act in parallel across wires (3 layers)
        for q in range(n_qubits):
            wire_t[q] += 3

        if entanglement == "linear" and n_qubits > 1:
            for i in range(n_qubits - 1):
                t_gate = max(wire_t[i], wire_t[i + 1]) + 1
                wire_t[i] = t_gate
                wire_t[i + 1] = t_gate
        elif entanglement == "circular" and n_qubits > 1:
            for i in range(n_qubits):
                j = (i + 1) % n_qubits
                t_gate = max(wire_t[i], wire_t[j]) + 1
                wire_t[i] = t_gate
                wire_t[j] = t_gate

    return max(wire_t)


def compute_canonical_circuit_resources(
    n_qubits: int,
    depth: int,
    entanglement: str,
) -> dict[str, int | str]:
    """Single canonical resource-accounting routine across all QNN/controller modules."""
    logical_depth = compute_dag_circuit_depth(n_qubits=n_qubits, depth=depth, entanglement=entanglement)
    rotation_gates = 3 * n_qubits * depth

    if entanglement == "none" or n_qubits <= 1:
        cnot_gates = 0
    elif entanglement == "linear":
        cnot_gates = (n_qubits - 1) * depth
    elif entanglement == "circular":
        cnot_gates = n_qubits * depth
    else:
        raise ValueError(f"Unsupported entanglement '{entanglement}'.")

    total_gates = rotation_gates + cnot_gates
    circuit_trainable_params = 3 * n_qubits * depth
    readout_params = n_qubits + 1  # meas_weights (n_qubits) + scalar bias (1)
    trainable_parameters = circuit_trainable_params + readout_params

    return {
        "n_qubits": int(n_qubits),
        "depth": int(depth),
        "entanglement": str(entanglement),
        "circuit_depth": int(logical_depth),
        "cnot_gates": int(cnot_gates),
        "rotation_gates": int(rotation_gates),
        "total_gates": int(total_gates),
        "circuit_trainable_parameters": int(circuit_trainable_params),
        "readout_parameters": int(readout_params),
        "trainable_parameters": int(trainable_parameters),
        "resource_accounting_version": RESOURCE_ACCOUNTING_VERSION,
    }


def is_architecture_feasible(
    depth: int,
    cnot_gates: int,
    total_gates: int,
    trainable_parameters: int,
    budget: ResourceBudget | None = None,
    n_qubits: int | None = None,
) -> bool:
    """Verifies whether an architecture configuration respects hard resource constraints."""
    b = budget or ResourceBudget()
    if n_qubits is not None and n_qubits > b.max_qubits:
        return False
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
