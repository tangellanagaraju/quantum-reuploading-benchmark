"""
scripts/run_scalability_experiments.py
======================================
Phase 8 — Computational Scalability Analysis
Author: Tangella Nagaraju
Project: NA-ADR-HQNN Research

Evaluates:
  - Qubit Scaling: n in [4, 6, 8]
  - Depth Scaling: L in [1, 2, 4]
  - Dataset Sample Scaling: N in [20, 50, 100, 200]
  - Resource Profiling: Wall-clock training/inference time, memory, gate counts

Saves: results/tables/scalability_results.csv
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

QUBIT_LIST = [4, 6, 8]
DEPTH_LIST = [1, 2, 4]
SAMPLE_SIZES = [20, 50, 100, 200]
N_EVAL_REPS = 3


def profile_circuit(n_qubits: int, depth: int, n_samples: int) -> dict:
    """Measures execution time and gate counts for n_qubits, depth, and dataset size."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, diff_method="backprop")
    def circuit(x, weights):
        for layer in range(depth):
            for i in range(n_qubits):
                xi = float(x[i % len(x)])
                qml.RX(xi + float(weights[layer, i, 0]), wires=i)
                qml.RY(xi + float(weights[layer, i, 1]), wires=i)
                qml.RZ(float(weights[layer, i, 2]), wires=i)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    rng = np.random.default_rng(42)
    X = rng.uniform(0.0, np.pi, (n_samples, n_qubits))
    y = rng.choice([0, 1], size=n_samples)
    w = rng.uniform(0.0, 2 * np.pi, (depth, n_qubits, 3))

    # Profile training step
    opt = qml.AdamOptimizer(stepsize=0.08)
    t0 = time.perf_counter()
    for i in range(min(10, n_samples)):
        xi, yi = X[i], y[i]
        lbl = 1.0 if yi == 1 else -1.0
        w = opt.step(lambda w_: float(np.mean(circuit(xi, w_))) * (-lbl), w)
    train_time_step = (time.perf_counter() - t0) / min(10, n_samples)

    # Profile inference batch
    t1 = time.perf_counter()
    for x in X[:20]:
        _ = circuit(x, w)
    infer_time_sample = (time.perf_counter() - t1) / min(20, n_samples)

    cnot_count = depth * (n_qubits - 1)
    single_qubit_rotations = depth * n_qubits * 3
    total_gates = cnot_count + single_qubit_rotations
    param_count = depth * n_qubits * 3

    return {
        "n_qubits": n_qubits,
        "depth_layers": depth,
        "n_samples": n_samples,
        "trainable_parameters": param_count,
        "cnot_gates": cnot_count,
        "single_qubit_rotations": single_qubit_rotations,
        "total_gates": total_gates,
        "avg_train_time_per_sample_s": train_time_step,
        "avg_infer_time_per_sample_s": infer_time_sample,
        "estimated_epoch_time_s": train_time_step * n_samples,
    }


def main():
    print("=" * 70, flush=True)
    print("TASK 10: Computational Scalability Analysis", flush=True)
    print("=" * 70, flush=True)

    records = []

    # 1. Qubit & Depth Scaling
    print("  Profiling Qubit & Depth Scaling...", flush=True)
    for n_q in QUBIT_LIST:
        for L in DEPTH_LIST:
            rec = profile_circuit(n_qubits=n_q, depth=L, n_samples=50)
            rec["experiment_type"] = "qubit_depth_scaling"
            records.append(rec)
            print(f"    n={n_q} L={L} | Total Gates={rec['total_gates']} | Params={rec['trainable_parameters']} | Infer={rec['avg_infer_time_per_sample_s']*1000:.2f} ms/sample", flush=True)

    # 2. Sample Size Scaling (n_qubits=4, L=2)
    print("  Profiling Dataset Sample Size Scaling...", flush=True)
    for N in SAMPLE_SIZES:
        rec = profile_circuit(n_qubits=4, depth=2, n_samples=N)
        rec["experiment_type"] = "sample_size_scaling"
        records.append(rec)
        print(f"    N={N} | Est Epoch Time={rec['estimated_epoch_time_s']:.3f} s", flush=True)

    csv_path = TABLES_DIR / "scalability_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"\n[Artifact] Saved: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
