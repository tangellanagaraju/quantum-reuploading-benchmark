"""
scripts/run_noise_pilots.py
===========================
Pilot Quantum Noise Benchmarking Across Physical Error Channels
Author: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

Executes:
1. Mixed-state density matrix simulations on PennyLane 'default.mixed'.
2. Compares 3 physical Kraus channels:
   - Depolarizing channel
   - Amplitude Damping channel
   - Phase Damping channel
3. Sweeps noise rates p in {0.0, 0.001, 0.005, 0.01, 0.02}.
4. Evaluates performance degradation across circuit depths L in {1, 2, 4}.
5. Quantifies gate error accumulation and motivates adaptive depth pruning.
6. Saves results/tables/noise_pilot_results.csv.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import (  # noqa: E402
    load_raw_dataset,
    prepare_stratified_splits,
    preprocess_features,
)
from src.noise_models.noise_channels import apply_noise_channel  # noqa: E402

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

NOISE_RATES = [0.0, 0.001, 0.005, 0.01, 0.02]
CHANNELS = ["depolarizing", "amplitude_damping", "phase_damping"]
DEPTHS = [1, 2, 4]


def build_noisy_drq_qnode(n_qubits: int, n_layers: int, channel: str, p: float):
    """Builds a mixed-state PennyLane QNode with interleaved Kraus noise channels."""
    dev = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(x: np.ndarray, weights: np.ndarray):
        wires = list(range(n_qubits))

        for layer_idx in range(n_layers):
            # Data re-uploading and rotations
            for i in range(n_qubits):
                xi = float(x[i % len(x)])
                qml.RX(xi + float(weights[layer_idx, i, 0]), wires=i)
                qml.RY(xi + float(weights[layer_idx, i, 1]), wires=i)
                qml.RZ(float(weights[layer_idx, i, 2]), wires=i)

            # Entangling CNOT chain
            if n_qubits > 1:
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])

            # Physical noise channel applied after each layer
            apply_noise_channel(channel, p, wires)

        # Measurement: Ensemble PauliZ
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


def run_noise_pilots():
    print("=" * 80)
    print("Executing Pilot Quantum Noise Benchmarking (default.mixed)")
    print("=" * 80)

    # Load Breast Cancer 4-qubit dataset
    X_raw, y_raw, _ = load_raw_dataset("breast_cancer", seed=42)
    splits = prepare_stratified_splits(X_raw, y_raw, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
    processed = preprocess_features(splits, n_components=4, scale_to_quantum_angles=True)

    X_tr = processed["reduced"]["train"][:40]
    y_tr = processed["labels"]["train"][:40]
    X_va = processed["reduced"]["val"][:25]
    y_va = processed["labels"]["val"][:25]

    n_qubits = 4
    records = []

    # Train noiseless baseline weights first for each depth L
    trained_weights: dict[int, np.ndarray] = {}
    rng = np.random.default_rng(42)

    for L in DEPTHS:
        print(f"  Pre-training ideal weights for depth L={L}...")
        w = rng.uniform(0, 2 * np.pi, (L, n_qubits, 3))
        # Simple fast gradient optimization on noiseless device
        dev_pure = qml.device("default.qubit", wires=n_qubits)

        def _make_pure_circ(depth, d):
            @qml.qnode(d, diff_method="backprop")
            def _circ(x, weights):
                for layer_idx in range(depth):
                    for i in range(n_qubits):
                        xi = float(x[i % len(x)])
                        qml.RX(xi + float(weights[layer_idx, i, 0]), wires=i)
                        qml.RY(xi + float(weights[layer_idx, i, 1]), wires=i)
                        qml.RZ(float(weights[layer_idx, i, 2]), wires=i)
                    for i in range(n_qubits - 1):
                        qml.CNOT(wires=[i, i + 1])
                return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
            return _circ

        pure_circ = _make_pure_circ(L, dev_pure)
        opt = qml.AdamOptimizer(stepsize=0.08)
        for _ in range(12):
            for xi, yi in zip(X_tr[:20], y_tr[:20], strict=False):
                w = opt.step(
                    lambda w_, _xi=xi, _yi=yi, _c=pure_circ: np.mean(_c(_xi, w_)) * (1.0 if _yi == 0 else -1.0),
                    w,
                )

        trained_weights[L] = w

    # Now evaluate under noise grid
    for channel in CHANNELS:
        print(f"\n--- Noise Channel: {channel.upper()} ---")
        for p in NOISE_RATES:
            for L in DEPTHS:
                w = trained_weights[L]
                noisy_qnode = build_noisy_drq_qnode(n_qubits, L, channel, p)

                t0 = time.perf_counter()
                preds = []
                for x in X_va:
                    expvals = noisy_qnode(x, w)
                    pred = int(np.mean(expvals) < 0.0)
                    preds.append(pred)
                infer_time = time.perf_counter() - t0

                acc = float(accuracy_score(y_va, preds))
                bal_acc = float(balanced_accuracy_score(y_va, preds))
                f1 = float(f1_score(y_va, preds, average="macro", zero_division=0))

                cnot_count = L * (n_qubits - 1)
                total_gates = L * (n_qubits * 3 + (n_qubits - 1))

                rec = {
                    "dataset": "breast_cancer",
                    "n_qubits": n_qubits,
                    "depth_layers": L,
                    "total_gates": total_gates,
                    "cnot_gates": cnot_count,
                    "noise_channel": channel,
                    "noise_probability": p,
                    "val_accuracy": acc,
                    "val_balanced_accuracy": bal_acc,
                    "val_macro_f1": f1,
                    "infer_time": infer_time,
                }
                records.append(rec)
                print(f"  p={p:<5} | L={L} | Gates={total_gates:<2} | CNOTs={cnot_count:<2} | Acc={acc:.4f} | BalAcc={bal_acc:.4f} | F1={f1:.4f}")

    # Save to CSV
    csv_path = TABLES_DIR / "noise_pilot_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"\n[Artifact] Saved noise pilot results to: {csv_path}\n")


if __name__ == "__main__":
    run_noise_pilots()
