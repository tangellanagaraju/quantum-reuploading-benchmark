"""
scripts/transpile_quantum_circuits.py
=====================================
Phase 10 — Hardware-Aware Circuit Transpilation and Gate Profiler
Author: Tangella Nagaraju
Project: NA-ADR-HQNN Research

Transpiles logical circuits targeting IBM Eagle 127-qubit architecture
(native basis gates ['rz', 'sx', 'x', 'cx', 'id'] and linear coupling map)
across optimization levels 0, 1, 2, and 3.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.hardware_validation import create_qiskit_drq_circuit, profile_transpilation  # noqa: E402

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

BASIS_GATES = ["rz", "sx", "x", "cx", "id"]
COUPLING_MAP = [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]]


def main():
    print("=" * 70)
    print("PHASE 10 — QUANTUM CIRCUIT TRANSPILATION AND HARDWARE COMPILATION")
    print("=" * 70)

    # Synthetic sample features (4D) and dummy weights
    n_qubits = 4
    x_sample = np.array([0.5, 1.2, 2.1, 0.8])
    rng = np.random.default_rng(42)

    records = []
    
    # Models to transpile:
    # 1. FixedDRQ L=1
    # 2. FixedDRQ L=2
    # 3. FixedDRQ L=4
    # 4. NA-ADR-HQNN (Adaptive L=2, linear CNOTs)
    # 5. NA-ADR-HQNN (Decoupled L=2, 0 CNOTs)
    models = [
        {"name": "FixedDRQ_L1", "depth": 1, "entanglement": "linear", "alpha": 1.0},
        {"name": "FixedDRQ_L2", "depth": 2, "entanglement": "linear", "alpha": 1.0},
        {"name": "FixedDRQ_L4", "depth": 4, "entanglement": "linear", "alpha": 1.0},
        {"name": "NA_ADR_HQNN_Moderate", "depth": 2, "entanglement": "linear", "alpha": 0.95},
        {"name": "NA_ADR_HQNN_Severe", "depth": 2, "entanglement": "none", "alpha": 0.90},
    ]

    for m in models:
        weights = rng.uniform(0, 2 * np.pi, size=(m["depth"], n_qubits, 3))
        qc = create_qiskit_drq_circuit(
            features=x_sample,
            weights=weights,
            n_qubits=n_qubits,
            depth=m["depth"],
            entanglement=m["entanglement"],
            alpha=m["alpha"],
        )
        
        profiles = profile_transpilation(
            logical_circuit=qc,
            basis_gates=BASIS_GATES,
            coupling_map=COUPLING_MAP,
            optimization_levels=[0, 1, 2, 3],
            seed=42,
        )
        
        for p in profiles:
            records.append({
                "model": m["name"],
                "depth_layers": m["depth"],
                "entanglement": m["entanglement"],
                **p,
            })
            
    out_csv = TABLES_DIR / "transpiled_circuit_resources.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"\n[Artifact] Saved transpiled circuit profiles: {out_csv} ({len(records)} configurations)")

    # Print summary at optimization level 2
    print("\nTranspilation Summary at Optimization Level 2 (Standard Qiskit Production):")
    print("-" * 75)
    print(f"{'Model':<25} | {'Log Depth':<10} | {'Trans Depth':<12} | {'Log CNOT':<9} | {'Trans CNOT':<11} | {'SWAPs':<5}")
    print("-" * 75)
    for r in records:
        if r["optimization_level"] == 2:
            print(f"{r['model']:<25} | {r['logical_depth']:<10} | {r['transpiled_depth']:<12} | {r['logical_cnot_gates']:<9} | {r['transpiled_cnot_gates']:<11} | {r['swap_gates']:<5}")
    print("-" * 75 + "\n")


if __name__ == "__main__":
    main()
