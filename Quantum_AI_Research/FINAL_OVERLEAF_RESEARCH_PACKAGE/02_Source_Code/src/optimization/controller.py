"""src/optimization/controller.py
================================
Noise-Aware Architecture Selection Controller for QNNs
------------------------------------------------------
Researcher: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical NNs
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from src.optimization.resource_optimizer import (
    InfeasibleResourceBudgetException,
    ResourceBudget,
    compute_canonical_circuit_resources,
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

    def _canonical_profile(self) -> dict[str, int | str]:
        return compute_canonical_circuit_resources(
            n_qubits=self.n_qubits,
            depth=self.depth,
            entanglement=self.entanglement,
        )

    @property
    def cnot_gates(self) -> int:
        return int(self._canonical_profile()["cnot_gates"])

    @property
    def rotation_gates(self) -> int:
        return int(self._canonical_profile()["rotation_gates"])

    @property
    def total_gates(self) -> int:
        return int(self._canonical_profile()["total_gates"])

    @property
    def circuit_depth(self) -> int:
        return int(self._canonical_profile()["circuit_depth"])

    @property
    def circuit_trainable_parameters(self) -> int:
        return int(self._canonical_profile()["circuit_trainable_parameters"])

    @property
    def readout_parameters(self) -> int:
        return int(self._canonical_profile()["readout_parameters"])

    @property
    def trainable_parameters(self) -> int:
        return int(self._canonical_profile()["trainable_parameters"])


class NoiseAwareController:
    """Discrete Architecture Selection Controller.
    Selects optimal circuit configuration based on noise calibration, validation performance,
    and multi-objective resource constraints.
    """

    def __init__(self, budget: ResourceBudget | None = None) -> None:
        self.budget = budget or ResourceBudget()
        self.selection_history: list[dict[str, Any]] = []
        self.candidates: list[ArchitectureCandidate] = self.generate_candidate_space()

    def generate_candidate_space(
        self,
        n_qubits: int = 4,
        depths: tuple[int, ...] = (1, 2, 4, 6),
        entanglements: tuple[str, ...] = ("none", "linear", "circular"),
    ) -> list[ArchitectureCandidate]:
        """Generates the discrete candidate architecture search space."""
        cands = []
        for depth in depths:
            for ent in entanglements:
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
                n_qubits=cand.n_qubits,
            ):
                feasible.append(cand)

        if not feasible:
            raise InfeasibleResourceBudgetException(
                f"No candidate architecture satisfied resource budget: {self.budget}"
            )
        return feasible

    def select_global_best_fixed(
        self,
        candidates: list[ArchitectureCandidate],
        validation_losses_by_noise: dict[float, dict[str, float]],
        respect_budget: bool = True,
        selection_overhead_s: float = 0.0,
    ) -> tuple[ArchitectureCandidate, dict[str, Any]]:
        """Selects one globally fixed architecture minimizing mean validation loss across noise rates."""
        t0 = time.perf_counter()
        pool = self.filter_feasible_candidates(candidates) if respect_budget else list(candidates)
        noise_keys = sorted(validation_losses_by_noise.keys())
        scored = []
        scores_by_id = {}
        for cand in pool:
            mean_loss = float(sum(validation_losses_by_noise[p].get(cand.arch_id, 1.0) for p in noise_keys) / max(1, len(noise_keys)))
            scores_by_id[cand.arch_id] = {"mean_val_loss": mean_loss, "cnot_gates": cand.cnot_gates, "circuit_depth": cand.circuit_depth}
            scored.append((mean_loss, cand.cnot_gates, cand.circuit_depth, cand.arch_id, cand))
        scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        best = scored[0][4]
        elapsed = selection_overhead_s + (time.perf_counter() - t0)
        return best, {
            "policy": "global_best_fixed",
            "selected_arch_id": best.arch_id,
            "selected_depth": best.depth,
            "selected_entanglement": best.entanglement,
            "best_score": scored[0][0],
            "n_candidates_evaluated": len(pool),
            "n_feasible_candidates": len(pool),
            "selection_time_s": elapsed,
            "scores_table": scores_by_id,
            "justification": f"[global_best_fixed] Selected {best.arch_id} with mean_val_loss={scored[0][0]:.4f} across {len(noise_keys)} noise levels.",
        }

    def select_architecture(
        self,
        candidates: list[ArchitectureCandidate],
        validation_losses: dict[str, float],
        ideal_losses: dict[str, float] | None = None,
        p_eff: float = 0.0,
        policy: str = "objective_adaptive",
        selection_overhead_s: float = 0.0,
    ) -> tuple[ArchitectureCandidate, dict[str, Any]]:
        """Evaluates multi-objective score and deterministically selects an architecture.

        Supported policies (distinct information & computational budgets):
        - "objective_adaptive": Minimize L_val(p) + lambda_g*G_norm + lambda_d*D_norm + lambda_r*L_robust within ResourceBudget
        - "noise_unaware": Minimize L_val(0) + lambda_g*G_norm + lambda_d*D_norm within ResourceBudget (ignores noise)
        - "budget_constrained_val": Minimize L_val(p) only (lambda=0) within ResourceBudget
        - "unconstrained_val_tuned": Minimize L_val(p) only across ALL candidates ignoring ResourceBudget
        - "rule_based": Deterministic threshold heuristic within ResourceBudget (1 candidate evaluated)
        """
        valid_policies = {
            "objective_adaptive",
            "noise_unaware",
            "budget_constrained_val",
            "unconstrained_val_tuned",
            "rule_based",
        }
        if policy not in valid_policies:
            raise ValueError(f"Unknown selection policy '{policy}'. Expected one of {sorted(valid_policies)}.")

        t0 = time.perf_counter()
        if policy == "unconstrained_val_tuned":
            feasible = list(candidates)
        else:
            feasible = self.filter_feasible_candidates(candidates)

        if policy == "rule_based":
            target_d = self.get_noise_adaptive_depth(p_eff)
            target_e = self.get_noise_adaptive_entanglement(p_eff)
            matching = [c for c in feasible if c.depth == target_d and c.entanglement == target_e]
            if not matching:
                matching = sorted(feasible, key=lambda c: (abs(c.depth - target_d), c.entanglement != target_e, c.cnot_gates))
            best_cand = matching[0]
            v_loss = validation_losses.get(best_cand.arch_id, 1.0)
            elapsed = selection_overhead_s + (time.perf_counter() - t0)
            decision_log = {
                "policy": policy,
                "selected_arch_id": best_cand.arch_id,
                "selected_depth": best_cand.depth,
                "selected_entanglement": best_cand.entanglement,
                "p_eff": p_eff,
                "angle_scaling": self.compute_angle_scaling(p_eff),
                "best_score": v_loss,
                "n_candidates_evaluated": 1,
                "n_feasible_candidates": len(feasible),
                "selection_time_s": elapsed,
                "scores_table": {best_cand.arch_id: {"score": v_loss, "val_loss": v_loss}},
                "justification": f"Rule-based heuristic selected {best_cand.arch_id} within budget for p_eff={p_eff}.",
            }
            self.selection_history.append(decision_log)
            return best_cand, decision_log

        scored_candidates = []
        scores_by_id = {}

        if policy in ("budget_constrained_val", "unconstrained_val_tuned"):
            active_budget = ResourceBudget(
                max_qubits=self.budget.max_qubits,
                max_circuit_depth=self.budget.max_circuit_depth,
                max_cnot_gates=self.budget.max_cnot_gates,
                max_total_gates=self.budget.max_total_gates,
                max_trainable_parameters=self.budget.max_trainable_parameters,
                D_max=self.budget.D_max,
                G_max=self.budget.G_max,
                P_max=self.budget.P_max,
                lambda_g=0.0,
                lambda_d=0.0,
                lambda_r=0.0,
            )
        else:
            active_budget = self.budget

        for cand in feasible:
            if policy == "noise_unaware" and ideal_losses is not None:
                v_loss = ideal_losses.get(cand.arch_id, validation_losses.get(cand.arch_id, 1.0))
                id_loss = v_loss
            else:
                v_loss = validation_losses.get(cand.arch_id, 1.0)
                id_loss = (ideal_losses or {}).get(cand.arch_id, v_loss)

            l_robust = 0.0 if policy == "noise_unaware" else compute_robustness_loss(v_loss, id_loss)

            score = evaluate_multi_objective_score(
                val_loss=v_loss,
                depth=cand.circuit_depth,
                cnot_gates=cand.cnot_gates,
                robustness_loss=l_robust,
                budget=active_budget,
            )

            scores_by_id[cand.arch_id] = {
                "score": score,
                "val_loss": v_loss,
                "robustness_loss": l_robust,
                "cnot_gates": cand.cnot_gates,
                "circuit_depth": cand.circuit_depth,
                "total_gates": cand.total_gates,
            }

            scored_candidates.append(
                (score, v_loss, cand.cnot_gates, cand.circuit_depth, cand.arch_id, cand)
            )

        scored_candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
        best_tuple = scored_candidates[0]
        best_candidate = best_tuple[5]
        elapsed = selection_overhead_s + (time.perf_counter() - t0)

        decision_log = {
            "policy": policy,
            "selected_arch_id": best_candidate.arch_id,
            "selected_depth": best_candidate.depth,
            "selected_entanglement": best_candidate.entanglement,
            "p_eff": p_eff,
            "angle_scaling": self.compute_angle_scaling(p_eff),
            "best_score": best_tuple[0],
            "n_candidates_evaluated": len(feasible),
            "n_feasible_candidates": len(feasible),
            "selection_time_s": elapsed,
            "scores_table": scores_by_id,
            "justification": (
                f"[{policy}] Selected {best_candidate.arch_id} with score {best_tuple[0]:.4f} "
                f"(val_loss={best_tuple[1]:.4f}, CNOTs={best_candidate.cnot_gates}, "
                f"depth={best_candidate.circuit_depth}) under p_eff={p_eff}."
            ),
        }

        self.selection_history.append(decision_log)
        return best_candidate, decision_log
