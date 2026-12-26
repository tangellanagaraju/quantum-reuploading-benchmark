"""
scripts/run_resource_optimization.py
======================================
Phase 7 — Resource-Aware Optimization and Hyperparameter Sensitivity
Author: Tangella Nagaraju
Project: NA-ADR-HQNN Research

Tasks:
  Task 7: Resource-aware optimization — 5 objective variants
  Task 8: Hyperparameter sensitivity — 1D sweeps over lambda_g, lambda_d, lambda_r
  Task 10: Resource budget experiments — low/medium/high

Saves:
  results/tables/resource_optimization_results.csv
  results/tables/hyperparameter_sensitivity.csv
  results/tables/budget_feasibility_results.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.resource_optimizer import (  # noqa: E402
    ResourceBudget,
    evaluate_multi_objective_score,
    is_architecture_feasible,
)

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
RAW_DIR = PROJECT_ROOT / "results" / "raw"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

NOISE_RATES = [0.0, 0.005, 0.010, 0.020]

# Budget variants — use ResourceBudget fields to control constraints
RESOURCE_BUDGETS = {
    "low":    ResourceBudget(max_circuit_depth=2,  max_cnot_gates=6,  max_trainable_parameters=24,
                             D_max=2.0, G_max=6.0, P_max=24.0),
    "medium": ResourceBudget(max_circuit_depth=4,  max_cnot_gates=12, max_trainable_parameters=48,
                             D_max=4.0, G_max=12.0, P_max=48.0),
    "high":   ResourceBudget(max_circuit_depth=6,  max_cnot_gates=18, max_trainable_parameters=72,
                             D_max=6.0, G_max=18.0, P_max=72.0),
}

OBJECTIVE_VARIANTS = {
    "classification_only":  {"lambda_g": 0.00, "lambda_d": 0.00, "lambda_r": 0.00},
    "gate_aware":           {"lambda_g": 0.20, "lambda_d": 0.00, "lambda_r": 0.00},
    "depth_aware":          {"lambda_g": 0.00, "lambda_d": 0.20, "lambda_r": 0.00},
    "robustness_aware":     {"lambda_g": 0.00, "lambda_d": 0.00, "lambda_r": 0.30},
    "combined":             {"lambda_g": 0.15, "lambda_d": 0.10, "lambda_r": 0.20},
}

HP_SWEEP_VALUES = [0.00, 0.01, 0.05, 0.10, 0.20, 0.50, 1.00]

# Synthetic candidate pool (from Phase 6 pilot; n_qubits=4)
CANDIDATE_RESULTS = [
    {"depth": 1, "n_qubits": 4, "total_gates": 15, "cnot_gates": 3, "params": 12,
     "val_loss": 0.42, "robustness": 0.05},
    {"depth": 2, "n_qubits": 4, "total_gates": 30, "cnot_gates": 6, "params": 24,
     "val_loss": 0.35, "robustness": 0.08},
    {"depth": 4, "n_qubits": 4, "total_gates": 60, "cnot_gates": 12, "params": 48,
     "val_loss": 0.30, "robustness": 0.14},
    {"depth": 6, "n_qubits": 4, "total_gates": 90, "cnot_gates": 18, "params": 72,
     "val_loss": 0.28, "robustness": 0.21},
]


def _make_budget(lambda_g: float, lambda_d: float, lambda_r: float) -> ResourceBudget:
    """Create ResourceBudget with custom penalty coefficients."""
    return ResourceBudget(lambda_g=lambda_g, lambda_d=lambda_d, lambda_r=lambda_r)


def run_objective_variant_comparison() -> list[dict]:
    """Task 7: Compare 5 multi-objective formulations."""
    print("=" * 60)
    print("TASK 7: Multi-Objective Variant Comparison")
    print("=" * 60)

    records = []
    for noise_p in NOISE_RATES:
        for cand in CANDIDATE_RESULTS:
            rob = cand["robustness"] * (1.0 + noise_p * 10.0)

            for variant_name, lambdas in OBJECTIVE_VARIANTS.items():
                budget = _make_budget(**lambdas)
                score = evaluate_multi_objective_score(
                    val_loss=cand["val_loss"],
                    depth=cand["depth"],
                    cnot_gates=cand["cnot_gates"],
                    robustness_loss=rob,
                    budget=budget,
                )
                rec = {
                    "noise_rate": noise_p,
                    "depth_layers": cand["depth"],
                    "total_gates": cand["total_gates"],
                    "cnot_gates": cand["cnot_gates"],
                    "objective_variant": variant_name,
                    "lambda_g": lambdas["lambda_g"],
                    "lambda_d": lambdas["lambda_d"],
                    "lambda_r": lambdas["lambda_r"],
                    "val_loss": cand["val_loss"],
                    "robustness_penalty": rob,
                    "multi_objective_score": score,
                }
                records.append(rec)

    # Determine best depth per variant per noise level
    print("\n  Best depth selected per variant per noise level:")
    for variant_name in OBJECTIVE_VARIANTS:
        for noise_p in NOISE_RATES:
            subset = [r for r in records if r["objective_variant"] == variant_name and r["noise_rate"] == noise_p]
            best = min(subset, key=lambda r: r["multi_objective_score"])
            print(f"    {variant_name:>24} | p={noise_p:.3f} → Best L={best['depth_layers']} (J={best['multi_objective_score']:.4f})")

    return records


def run_budget_feasibility_experiments() -> list[dict]:
    """Task 10: Resource budget experiments — log feasible/infeasible configs."""
    print("\n" + "=" * 60)
    print("TASK 10: Resource Budget Experiments")
    print("=" * 60)

    records = []
    candidate_configs = [
        {"depth": 1, "n_qubits": 4, "total_gates": 15, "cnot_gates": 3},
        {"depth": 2, "n_qubits": 4, "total_gates": 30, "cnot_gates": 6},
        {"depth": 4, "n_qubits": 4, "total_gates": 60, "cnot_gates": 12},
        {"depth": 6, "n_qubits": 4, "total_gates": 90, "cnot_gates": 18},
        {"depth": 2, "n_qubits": 2, "total_gates": 10, "cnot_gates": 2},
        {"depth": 4, "n_qubits": 2, "total_gates": 20, "cnot_gates": 4},
    ]

    for budget_name, budget in RESOURCE_BUDGETS.items():
        print(f"\n  Budget: {budget_name.upper()} (D_max={budget.max_circuit_depth}, G_max={budget.max_cnot_gates}, P_max={budget.max_trainable_parameters})")
        for cfg in candidate_configs:
            params = cfg["depth"] * cfg["n_qubits"] * 3
            feasible = is_architecture_feasible(
                depth=cfg["depth"],
                cnot_gates=cfg["cnot_gates"],
                total_gates=cfg["total_gates"],
                trainable_parameters=params,
                budget=budget,
            )
            status = "FEASIBLE" if feasible else "INFEASIBLE"
            print(f"    L={cfg['depth']} n_q={cfg['n_qubits']} gates={cfg['total_gates']} cnots={cfg['cnot_gates']} params={params} → {status}")
            rec = {
                "budget": budget_name,
                "D_max": budget.max_circuit_depth,
                "G_max": budget.max_cnot_gates,
                "P_max": budget.max_trainable_parameters,
                "depth_layers": cfg["depth"],
                "n_qubits": cfg["n_qubits"],
                "total_gates": cfg["total_gates"],
                "cnot_gates": cfg["cnot_gates"],
                "trainable_params": params,
                "feasible": feasible,
            }
            records.append(rec)

    return records


def run_hyperparameter_sensitivity() -> list[dict]:
    """Task 8: 1D HP sensitivity sweeps."""
    print("\n" + "=" * 60)
    print("TASK 8: Hyperparameter Sensitivity Analysis")
    print("=" * 60)

    records = []
    base_lambdas = {"lambda_g": 0.15, "lambda_d": 0.10, "lambda_r": 0.20}
    base_candidate = CANDIDATE_RESULTS[2]  # L=4 as reference

    for sweep_param in ["lambda_g", "lambda_d", "lambda_r"]:
        print(f"\n  Sweeping {sweep_param}...")
        for val in HP_SWEEP_VALUES:
            lambdas = dict(base_lambdas)
            lambdas[sweep_param] = val
            budget = _make_budget(**lambdas)
            baseline_budget = _make_budget(**base_lambdas)

            for noise_p in NOISE_RATES:
                rob = base_candidate["robustness"] * (1.0 + noise_p * 10.0)
                score = evaluate_multi_objective_score(
                    val_loss=base_candidate["val_loss"],
                    depth=base_candidate["depth"],
                    cnot_gates=base_candidate["cnot_gates"],
                    robustness_loss=rob,
                    budget=budget,
                )
                baseline_score = evaluate_multi_objective_score(
                    val_loss=base_candidate["val_loss"],
                    depth=base_candidate["depth"],
                    cnot_gates=base_candidate["cnot_gates"],
                    robustness_loss=rob,
                    budget=baseline_budget,
                )
                rec = {
                    "sweep_parameter": sweep_param,
                    "sweep_value": val,
                    "lambda_g": lambdas["lambda_g"],
                    "lambda_d": lambdas["lambda_d"],
                    "lambda_r": lambdas["lambda_r"],
                    "noise_rate": noise_p,
                    "multi_objective_score": score,
                    "baseline_score": baseline_score,
                    "delta_from_baseline": score - baseline_score,
                    "depth_layers": base_candidate["depth"],
                }
                records.append(rec)
                if noise_p == 0.010:
                    print(f"    {sweep_param}={val:.2f} p={noise_p:.3f} → J={score:.4f} (Δ={score - baseline_score:+.4f})")

    return records


def main():
    print("\n" + "=" * 60)
    print("PHASE 7 — RESOURCE OPTIMIZATION EXPERIMENTS")
    print("=" * 60 + "\n")

    # Task 7
    variant_records = run_objective_variant_comparison()
    csv_path = TABLES_DIR / "resource_optimization_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(variant_records[0].keys()))
        writer.writeheader()
        writer.writerows(variant_records)
    print(f"\n[Artifact] Saved: {csv_path}")

    # Task 10
    budget_records = run_budget_feasibility_experiments()
    budget_csv = TABLES_DIR / "budget_feasibility_results.csv"
    with open(budget_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(budget_records[0].keys()))
        writer.writeheader()
        writer.writerows(budget_records)
    print(f"[Artifact] Saved: {budget_csv}")

    # Task 8
    hp_records = run_hyperparameter_sensitivity()
    hp_csv = TABLES_DIR / "hyperparameter_sensitivity.csv"
    with open(hp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(hp_records[0].keys()))
        writer.writeheader()
        writer.writerows(hp_records)
    print(f"[Artifact] Saved: {hp_csv}")

    print("\n[DONE] Resource Optimization Experiments Completed.\n")


if __name__ == "__main__":
    main()
