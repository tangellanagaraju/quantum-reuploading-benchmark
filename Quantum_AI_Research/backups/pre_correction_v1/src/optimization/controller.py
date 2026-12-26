"""src/optimization/controller.py
================================
Noise-Aware Architecture Selection Controller for QNNs
------------------------------------------------------
Researcher: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical NNs
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.optimization.resource_optimizer import (
    InfeasibleResourceBudgetException,
    ResourceBudget,
    compute_robustness_loss,
    evaluate_multi_objective_score,
    is_architecture_feasible,
)


@dataclass
class ArchitectureCandidate:
    """Represents a discrete candidate quantum circuit architecture."""
    arch_id: str
    depth: int                    # Number of data re-uploading layers L
    entanglement: str             # "none", "linear", "circular"
    n_qubits: int = 4
    angle_scaling_slope: float = 0.5

    @property
    def cnot_gates(self) -> int:
        if self.entanglement == "none" or self.n_qubits <= 1:
            return 0
        elif self.entanglement == "linear":
            return (self.n_qubits - 1) * self.depth
        elif self.entanglement == "circular":
            return self.n_qubits * self.depth
        return 0

    @property
    def rotation_gates(self) -> int:
        return 3 * self.n_qubits * self.depth

    @property
    def total_gates(self) -> int:
        return self.rotation_gates + self.cnot_gates

    @property
    def circuit_depth(self) -> int:
        # Depth scaling: 3 per layer for single-qubit + CNOT chain depth
        cnot_depth = 0 if self.entanglement == "none" else (2 if self.n_qubits > 2 else 1)
        return (3 + cnot_depth) * self.depth

    @property
    def trainable_parameters(self) -> int:
        return 3 * self.n_qubits * self.depth


class NoiseAwareController:
    """Discrete Architecture Selection Controller.
    Selects optimal circuit configuration based on noise calibration, validation performance,
    and multi-objective resource constraints.
    """

    def __init__(self, budget: ResourceBudget | None = None) -> None:
        self.budget = budget or ResourceBudget()
        self.selection_history: list[dict[str, Any]] = []
        self.candidates: list[ArchitectureCandidate] = self.generate_candidate_space()

    def generate_candidate_space(self, n_qubits: int = 4) -> list[ArchitectureCandidate]:
        """Generates the discrete candidate architecture search space."""
        cands = []
        for depth in [1, 2, 3, 4]:
            for ent in ["none", "linear", "circular"]:
                cands.append(ArchitectureCandidate(
                    arch_id=f"L{depth}_{ent}",
                    depth=depth,
                    entanglement=ent,
                    n_qubits=n_qubits,
                ))
        return cands

    def tie_break(self, scored_items: list[tuple[float, ArchitectureCandidate]]) -> ArchitectureCandidate:
        """Deterministic tie-breaking prioritizing lower CNOTs and shallower depth."""
        # Treat scores within 1e-4 tolerance as ties
        sorted_cands = sorted(
            scored_items,
            key=lambda x: (round(x[0], 4), x[1].cnot_gates, x[1].circuit_depth)
        )
        return sorted_cands[0][1]

    def get_noise_adaptive_depth(self, p_eff: float) -> int:
        """Determines the base theoretical depth recommendation from effective noise rate."""
        if p_eff <= 0.002:
            return 4
        elif p_eff <= 0.008:
            return 3
        elif p_eff <= 0.020:
            return 2
        else:
            return 1

    def get_noise_adaptive_entanglement(self, p_eff: float) -> str:
        """Prunes error-vulnerable two-qubit CNOT gates when noise exceeds critical threshold."""
        if p_eff >= 0.020:
            return "none"   # Active CNOT decoupling
        return "linear"

    def compute_angle_scaling(self, p_eff: float, slope: float = 0.5, min_val: float = 0.10) -> float:
        """Computes the rotation angle contraction factor: alpha(p) = max(0.1, 1 - slope * p)."""
        return max(min_val, float(1.0 - slope * p_eff))

    def filter_feasible_candidates(
        self,
        candidates: list[ArchitectureCandidate],
    ) -> list[ArchitectureCandidate]:
        """Filters out candidates violating hard resource constraints."""
        feasible = []
        for cand in candidates:
            if is_architecture_feasible(
                depth=cand.circuit_depth,
                cnot_gates=cand.cnot_gates,
                total_gates=cand.total_gates,
                trainable_parameters=cand.trainable_parameters,
                budget=self.budget,
            ):
                feasible.append(cand)

        if not feasible:
            raise InfeasibleResourceBudgetException(
                f"No candidate architecture satisfied resource budget: {self.budget}"
            )
        return feasible

    def select_architecture(
        self,
        candidates: list[ArchitectureCandidate],
        validation_losses: dict[str, float],
        ideal_losses: dict[str, float] | None = None,
        p_eff: float = 0.0,
    ) -> tuple[ArchitectureCandidate, dict[str, Any]]:
        """Evaluates multi-objective score and deterministically selects the optimal architecture.

        Parameters
        ----------
        candidates : list of ArchitectureCandidate
        validation_losses : dict of {arch_id: val_loss}
        ideal_losses : dict of {arch_id: ideal_val_loss} (for robustness loss calculation)
        p_eff : estimated physical noise rate

        Returns
        -------
        best_candidate : ArchitectureCandidate
        decision_log : dict containing full audit trail and scores
        """
        feasible = self.filter_feasible_candidates(candidates)

        scored_candidates = []
        scores_by_id = {}

        for cand in feasible:
            v_loss = validation_losses.get(cand.arch_id, 1.0)
            id_loss = (ideal_losses or {}).get(cand.arch_id, v_loss)
            l_robust = compute_robustness_loss(v_loss, id_loss)

            score = evaluate_multi_objective_score(
                val_loss=v_loss,
                depth=cand.circuit_depth,
                cnot_gates=cand.cnot_gates,
                robustness_loss=l_robust,
                budget=self.budget,
            )

            scores_by_id[cand.arch_id] = {
                "score": score,
                "val_loss": v_loss,
                "robustness_loss": l_robust,
                "cnot_gates": cand.cnot_gates,
                "circuit_depth": cand.circuit_depth,
                "total_gates": cand.total_gates,
            }

            # Tuple for deterministic lexicographic tie-breaking:
            # (score, val_loss, cnot_gates, circuit_depth, arch_id)
            scored_candidates.append(
                (score, v_loss, cand.cnot_gates, cand.circuit_depth, cand.arch_id, cand)
            )

        # Sort ascending (lower score is better)
        scored_candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
        best_tuple = scored_candidates[0]
        best_candidate = best_tuple[5]

        decision_log = {
            "selected_arch_id": best_candidate.arch_id,
            "selected_depth": best_candidate.depth,
            "selected_entanglement": best_candidate.entanglement,
            "p_eff": p_eff,
            "angle_scaling": self.compute_angle_scaling(p_eff),
            "best_score": best_tuple[0],
            "scores_table": scores_by_id,
            "justification": (
                f"Selected {best_candidate.arch_id} with score {best_tuple[0]:.4f} "
                f"(val_loss={best_tuple[1]:.4f}, CNOTs={best_candidate.cnot_gates}, "
                f"depth={best_candidate.circuit_depth}) under p_eff={p_eff}."
            ),
        }

        self.selection_history.append(decision_log)
        return best_candidate, decision_log
