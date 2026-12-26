"""
scripts/build_phase7_notebooks.py
=================================
Builds the 3 Phase 7 Research Notebooks:
  1. notebooks/advanced_quantum_noise.ipynb
  2. notebooks/noise_robustness_analysis.ipynb
  3. notebooks/pareto_optimization.ipynb

Researcher: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)


def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3.10",
            },
            "orig_nbformat": 4,
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")],
    }


def code_cell(code):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().split("\n")],
    }


def build_nb_advanced_quantum_noise():
    cells = [
        md_cell("""# Phase 7 — Advanced Quantum Noise Channels & Density Matrix Simulation

**Researcher:** Tangella Nagaraju
**Project:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks
**Backend:** PennyLane `default.mixed` (mixed-state density matrix formalism)

---

### Objectives
1. Implement and verify 9 physical noise channels via Kraus operators $\\{K_k\\}$.
2. Verify trace preservation $\\sum_k K_k^\\dagger K_k = \\mathbb{I}$ and density matrix validity $\\mathrm{Tr}(\\rho)=1, \\rho \\ge 0$.
3. Validate zero-noise equivalence between `default.qubit` and `default.mixed` at $p=0.0$.
4. Profile realistic IBM transmon thermal relaxation ($T_1, T_2$, gate times) and classical SPAM readout errors.
"""),
        code_cell("""import sys
from pathlib import Path
import numpy as np
import pennylane as qml

# Ensure project root is in path
project_root = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.noise_models.noise_channels import (
    depolarizing_kraus,
    amplitude_damping_kraus,
    phase_damping_kraus,
    bit_flip_kraus,
    phase_flip_kraus,
    thermal_relaxation_kraus,
    coherent_rotation_kraus,
    verify_trace_preservation,
    verify_density_matrix,
    create_noisy_qnode,
    verify_zero_noise_equivalence,
    ReadoutErrorModel,
)

print("PennyLane version:", qml.__version__)
print("All noise model components imported successfully.")
"""),
        md_cell("""## 1. Kraus Operator Trace Preservation Verification
For any physical quantum channel $\\mathcal{E}(\\rho) = \\sum_k K_k \\rho K_k^\\dagger$, trace preservation requires:
$$\\sum_k K_k^\\dagger K_k = \\mathbb{I}$$
"""),
        code_cell("""p_vals = [0.0, 0.01, 0.05, 0.10, 0.20]
channels = {
    "Depolarizing": depolarizing_kraus,
    "Amplitude Damping": amplitude_damping_kraus,
    "Phase Damping": phase_damping_kraus,
    "Bit-Flip": bit_flip_kraus,
    "Phase-Flip": phase_flip_kraus,
}

print(f"{'Channel':<20} | " + " | ".join([f"p={p:<5}" for p in p_vals]))
print("-" * 65)
for name, fn in channels.items():
    checks = [str(verify_trace_preservation(fn(p))) for p in p_vals]
    print(f"{name:<20} | " + " | ".join([f"{c:<7}" for c in checks]))
"""),
        md_cell("""## 2. Zero-Noise Equivalence Check
Verifying that at $p=0.0$, simulation on `default.mixed` produces expectation values identical to pure-state `default.qubit`.
"""),
        code_cell("""def test_circuit(x, weights, wires):
    qml.RX(x[0], wires=wires[0])
    qml.RY(x[1], wires=wires[1])
    qml.CNOT(wires=[wires[0], wires[1]])

x = np.array([0.75, 1.25])
is_equiv = verify_zero_noise_equivalence(test_circuit, args=(x, None), n_qubits=2)
print("Zero-noise equivalence verified (default.qubit == default.mixed):", is_equiv)
"""),
        md_cell("""## 3. Physical IBM Transmon Thermal Relaxation Model
Calibrated parameters: $T_1 = 50\\,\\mu\\mathrm{s}$, $T_2 = 70\\,\\mu\\mathrm{s}$, single-qubit gate duration $\\tau_g = 50\\,\\mathrm{ns}$.
"""),
        code_cell("""t1_us = 50.0
t2_us = 70.0
tg_us = 0.050

kraus_thermal = thermal_relaxation_kraus(t1_us, t2_us, tg_us)
print(f"Generated {len(kraus_thermal)} Kraus operators for thermal relaxation.")
for idx, K in enumerate(kraus_thermal):
    print(f"K_{idx} shape: {K.shape}, Frobenius norm: {np.linalg.norm(K):.4f}")
"""),
        md_cell("""## 4. Readout Error (Classical SPAM Confusion Matrix)
Evaluating measurement confusion with error probabilities $p_{01} = 0.02, p_{10} = 0.02$.
"""),
        code_cell("""readout = ReadoutErrorModel(p01=0.02, p10=0.02)
print("Readout Confusion Matrix M:")
print(readout.confusion_matrix)

clean_expvals = np.array([1.0, 0.5, 0.0, -0.5, -1.0])
noisy_expvals = readout.apply_to_expvals(clean_expvals)
print("\\nClean Expectation Values: ", clean_expvals)
print("Noisy (Attenuated):        ", np.round(noisy_expvals, 4))
"""),
    ]
    return make_notebook(cells)


def build_nb_noise_robustness_analysis():
    cells = [
        md_cell("""# Phase 7 — Quantum Noise Robustness & Multi-Scenario Benchmarking

**Researcher:** Tangella Nagaraju
**Project:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

---

### Objectives
1. Inspect empirical validation results across noise rates $p \\in [0.0, 0.050]$.
2. Compare training/inference noise scenarios (A: Ideal, B: Unaware, C: Noise-Aware, D: Transfer).
3. Analyze finite measurement shot sampling convergence (512, 1024, 4096 vs. analytic).
4. Evaluate entanglement topology $\\times$ noise interactions (Linear vs. Circular vs. None).
"""),
        code_cell("""import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

project_root = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
tables_dir = project_root / "results" / "tables"

# Load empirical results
df_rob = pd.read_csv(tables_dir / "noise_robustness_results.csv")
df_sc = pd.read_csv(tables_dir / "noise_scenario_results.csv")
df_ent = pd.read_csv(tables_dir / "entanglement_noise_results.csv")
df_shot = pd.read_csv(tables_dir / "shot_experiment_results.csv")

print(f"Loaded {len(df_rob)} robustness records, {len(df_sc)} scenario records, {len(df_shot)} shot records.")
"""),
        md_cell("""## 1. Noise Robustness Across Circuit Depths (Breast Cancer)"""),
        code_cell("""bc_rob = df_rob[df_rob['dataset'] == 'breast_cancer']
summary_rob = bc_rob.groupby(['model', 'noise_rate'])[['val_accuracy', 'val_macro_f1']].mean().unstack(level=0)
display(summary_rob.round(4))
"""),
        md_cell("""## 2. Training and Inference Noise Scenarios A–D"""),
        code_cell("""summary_sc = df_sc.groupby(['scenario_name', 'infer_noise'])[['val_accuracy', 'val_macro_f1']].mean().unstack(level=0)
display(summary_sc.round(4))
"""),
        md_cell("""## 3. Finite Measurement Shot Analysis"""),
        code_cell("""bc_shot = df_shot[df_shot['dataset'] == 'breast_cancer']
summary_shot = bc_shot.groupby(['shots', 'noise_rate'])['val_accuracy'].mean().unstack(level=0)
display(summary_shot.round(4))
"""),
        md_cell("""## 4. Entanglement Topology $\\times$ Noise Interaction"""),
        code_cell("""summary_ent = df_ent.groupby(['entanglement', 'noise_rate'])[['val_accuracy', 'val_macro_f1']].mean().unstack(level=0)
display(summary_ent.round(4))
"""),
    ]
    return make_notebook(cells)


def build_nb_pareto_optimization():
    cells = [
        md_cell("""# Phase 7 — Multi-Objective Resource Optimization & Pareto Frontier

**Researcher:** Tangella Nagaraju
**Project:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

---

### Objectives
1. Multi-objective objective formulation:
   $$J(\\theta, a) = \\mathcal{L}_{\\mathrm{cls}} + \\lambda_g \\widetilde{G} + \\lambda_d \\widetilde{D} + \\lambda_r \\mathcal{L}_{\\mathrm{robust}}$$
2. Inspect Pareto-optimal frontiers (Macro F1 vs. Two-Qubit CNOT Gates).
3. Evaluate 10-variant systematic ablation study.
4. Assess gradient variance and trainability under noise.
"""),
        code_cell("""import sys
from pathlib import Path
import pandas as pd
import numpy as np

project_root = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
tables_dir = project_root / "results" / "tables"

df_pareto = pd.read_csv(tables_dir / "pareto_frontier_results.csv")
df_opt = pd.read_csv(tables_dir / "resource_optimization_results.csv")
df_hp = pd.read_csv(tables_dir / "hyperparameter_sensitivity.csv")
df_budget = pd.read_csv(tables_dir / "budget_feasibility_results.csv")

print(f"Loaded {len(df_pareto)} Pareto records, {len(df_opt)} optimization records.")
"""),
        md_cell("""## 1. Multi-Objective Architecture Selection Across Noise Rates"""),
        code_cell("""display(df_opt.groupby(['objective_variant', 'noise_rate'])[['multi_objective_score', 'depth_layers']].mean().unstack(level=0).round(4))
"""),
        md_cell("""## 2. Pareto Frontier: Macro F1 vs. CNOT Budget"""),
        code_cell("""pareto_sub = df_pareto[['noise_rate', 'model', 'depth_layers', 'cnot_gates', 'val_macro_f1', 'pareto_f1_vs_cnots']]
display(pareto_sub[pareto_sub['pareto_f1_vs_cnots']].sort_values(by=['noise_rate', 'cnot_gates']))
"""),
        md_cell("""## 3. Resource Budget Feasibility (Low, Medium, High)"""),
        code_cell("""display(df_budget.pivot(index=['depth_layers', 'n_qubits'], columns='budget', values='feasible'))
"""),
        md_cell("""## 4. Hyperparameter Sensitivity: $\\lambda_g, \\lambda_d, \\lambda_r$"""),
        code_cell("""p01_hp = df_hp[df_hp['noise_rate'] == 0.010]
display(p01_hp.groupby(['sweep_parameter', 'sweep_value'])['multi_objective_score'].mean().unstack(level=0).round(4))
"""),
    ]
    return make_notebook(cells)


def main():
    print("Building Phase 7 Research Notebooks...")

    nb1 = build_nb_advanced_quantum_noise()
    nb2 = build_nb_noise_robustness_analysis()
    nb3 = build_nb_pareto_optimization()

    out1 = NOTEBOOKS_DIR / "advanced_quantum_noise.ipynb"
    out2 = NOTEBOOKS_DIR / "noise_robustness_analysis.ipynb"
    out3 = NOTEBOOKS_DIR / "pareto_optimization.ipynb"

    with open(out1, "w", encoding="utf-8") as f:
        json.dump(nb1, f, indent=2)
    print(f"  Saved: {out1}")

    with open(out2, "w", encoding="utf-8") as f:
        json.dump(nb2, f, indent=2)
    print(f"  Saved: {out2}")

    with open(out3, "w", encoding="utf-8") as f:
        json.dump(nb3, f, indent=2)
    print(f"  Saved: {out3}")

    # Numbered copies for logical sequence
    out1_num = NOTEBOOKS_DIR / "11_advanced_quantum_noise.ipynb"
    out2_num = NOTEBOOKS_DIR / "12_noise_robustness_analysis.ipynb"
    out3_num = NOTEBOOKS_DIR / "13_pareto_optimization.ipynb"

    with open(out1_num, "w", encoding="utf-8") as f:
        json.dump(nb1, f, indent=2)
    with open(out2_num, "w", encoding="utf-8") as f:
        json.dump(nb2, f, indent=2)
    with open(out3_num, "w", encoding="utf-8") as f:
        json.dump(nb3, f, indent=2)
    print("  Saved numbered copies: 11, 12, 13")

    print("[DONE] Notebooks built successfully.")


if __name__ == "__main__":
    main()
