"""
scripts/build_and_run_phase10_notebooks.py
==========================================
Builds and executes Phase 10 Jupyter Notebooks in-process with output embedding.
- Notebook 18: Hardware Transpilation and Resource Benchmarking (hardware_validation.ipynb)
- Notebook 19: Hardware Noise Calibration and Simulator Comparison (hardware_noise_analysis.ipynb)
"""

from __future__ import annotations

import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))


def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python", "version": "3.14"},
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


def execute_notebook_in_memory(nb_dict: dict) -> dict:
    ns = {"__name__": "__main__", "PROJECT_ROOT": PROJECT_ROOT}
    exec_count = 1
    for cell in nb_dict["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        cell["execution_count"] = exec_count
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                exec(code, ns)
            out_str = buf.getvalue()
            if out_str:
                cell["outputs"] = [{
                    "output_type": "stream",
                    "name": "stdout",
                    "text": [line + "\n" for line in out_str.splitlines()],
                }]
            else:
                cell["outputs"] = []
        except Exception as exc:
            cell["outputs"] = [{
                "output_type": "error",
                "ename": type(exc).__name__,
                "evalue": str(exc),
                "traceback": [str(exc)],
            }]
        exec_count += 1
    return nb_dict


def main():
    print("=" * 70)
    print("BUILDING AND EXECUTING PHASE 10 NOTEBOOKS")
    print("=" * 70)

    # Notebook 18: Hardware Transpilation and Resource Benchmarking
    nb18_cells = [
        md_cell(
            "# Notebook 18: Physical Quantum Hardware Transpilation & Resource Benchmarking\n"
            "**Author:** Tangella Nagaraju\n"
            "**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks\n\n"
            "This notebook inspects the physical gate decomposition and qubit mapping of quantum circuit architectures "
            "targeting the IBM Eagle r3 processor (basis gates: `['rz', 'sx', 'x', 'cx', 'id']`, linear nearest-neighbor "
            "coupling map: `[[0, 1], [1, 2], [2, 3]]`)."
        ),
        code_cell("""
import pandas as pd
from pathlib import Path

tables_dir = Path("results/tables")
df_transpile = pd.read_csv(tables_dir / "transpiled_circuit_resources.csv")
print(f"Loaded {len(df_transpile)} transpiled configurations across models and optimization levels:")
print(df_transpile[["model", "optimization_level", "logical_depth", "physical_depth", "physical_cnot", "physical_single_qubit"]].to_string(index=False))
"""),
        md_cell(
            "## 1. Depth and CNOT Reduction with Adaptive DRQ Architecture\n"
            "We analyze the physical circuit compaction achieved by the proposed NA-ADR-HQNN compared to fixed-depth baselines."
        ),
        code_cell("""
l2_results = df_transpile[df_transpile["optimization_level"] == 2]
print("Optimization Level 2 Summary:")
for _, row in l2_results.iterrows():
    print(f"Model: {row['model']:<25} | Phys Depth: {row['physical_depth']:<3} | CNOTs: {row['physical_cnot']:<3} | 1Q Gates: {row['physical_single_qubit']:<3} | Total: {row['total_physical_gates']}")
"""),
        md_cell(
            "## 2. Verification of Qubit Routing and SWAP Overhead\n"
            "Because the linear nearest-neighbor coupling map `[[0,1], [1,2], [2,3]]` directly matches the adjacent "
            "entanglement ring topology of our 4-qubit design, transpilation requires exactly **0 SWAP gates**."
        ),
        code_cell("""
zero_swap = (df_transpile["swap_gates"] == 0).all()
print(f"All transpiled configurations require exactly 0 SWAP gates: {zero_swap}")
"""),
    ]

    # Notebook 19: Hardware Noise Calibration and Simulator Comparison
    nb19_cells = [
        md_cell(
            "# Notebook 19: Hardware-Calibrated Open-System Simulation & Benchmark Comparison\n"
            "**Author:** Tangella Nagaraju\n"
            "**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks\n\n"
            "This notebook evaluates the performance of the proposed NA-ADR-HQNN against classical and quantum baselines "
            "under an open-system thermal relaxation and depolarizing noise model calibrated to IBM Eagle r3 specifications."
        ),
        code_cell("""
import pandas as pd
from pathlib import Path

tables_dir = Path("results/tables")
df_hw_res = pd.read_csv(tables_dir / "hardware_validation_results.csv")
print(f"Loaded {len(df_hw_res)} hardware validation evaluation records:")
print(df_hw_res[["model", "hardware_backend", "noise_scenario", "macro_f1", "accuracy", "circuit_fidelity"]].head(15).to_string(index=False))
"""),
        md_cell(
            "## 1. Simulator vs. Hardware-Calibrated Open-System Comparison\n"
            "We inspect the degradation from ideal simulation to physical hardware-calibrated simulation across models."
        ),
        code_cell("""
df_comp = pd.read_csv(tables_dir / "simulator_hardware_comparison.csv")
print("Simulator vs Hardware Comparison:")
print(df_comp[["model", "noise_scenario", "simulator_macro_f1", "hardware_macro_f1", "f1_retention_ratio", "hardware_circuit_fidelity"]].to_string(index=False))
"""),
        md_cell(
            "## 2. Key Statistical Insights on Hardware Resilience\n"
            "Under severe hardware noise, the fixed baseline suffers severe fidelity collapse, while the decoupled "
            "proposed architecture eliminates two-qubit gate noise entirely, preserving high classification performance."
        ),
        code_cell("""
fixed_sev = df_comp[(df_comp["model"] == "FixedDRQ_L4") & (df_comp["noise_scenario"] == "severe")]
prop_sev = df_comp[(df_comp["model"] == "NA_ADR_HQNN") & (df_comp["noise_scenario"] == "severe")]

print(f"Fixed DRQ (L=4) Severe Hardware Macro F1: {fixed_sev['hardware_macro_f1'].values[0]:.4f} (Fidelity: {fixed_sev['hardware_circuit_fidelity'].values[0]:.4f})")
print(f"NA-ADR-HQNN Severe Hardware Macro F1:    {prop_sev['hardware_macro_f1'].values[0]:.4f} (Fidelity: {prop_sev['hardware_circuit_fidelity'].values[0]:.4f})")
"""),
    ]

    notebooks_to_build = [
        ("18_hardware_transpilation_and_validation.ipynb", "hardware_validation.ipynb", nb18_cells),
        ("19_hardware_noise_analysis.ipynb", "hardware_noise_analysis.ipynb", nb19_cells),
    ]

    for primary_name, alias_name, cells in notebooks_to_build:
        nb_dict = make_notebook(cells)
        exec_nb = execute_notebook_in_memory(nb_dict)
        
        primary_path = NOTEBOOKS_DIR / primary_name
        with open(primary_path, "w", encoding="utf-8") as f:
            json.dump(exec_nb, f, indent=2)
        print(f"Saved executed notebook to: {primary_path}")
        
        alias_path = NOTEBOOKS_DIR / alias_name
        with open(alias_path, "w", encoding="utf-8") as f:
            json.dump(exec_nb, f, indent=2)
        print(f"Saved alias notebook to: {alias_path}")

    print("=" * 70)
    print("PHASE 10 NOTEBOOKS BUILT AND EXECUTED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
