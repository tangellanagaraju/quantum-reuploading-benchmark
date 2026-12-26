"""
scripts/run_shot_experiments.py
=================================
Phase 7 — Measurement Shot Analysis
Author: Tangella Nagaraju
Project: NA-ADR-HQNN Research

Compares:
  - Exact expectation values (shots=None, analytic density matrix)
  - 512 shots
  - 1024 shots
  - 4096 shots

Saves: results/tables/shot_experiment_results.csv
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import load_raw_dataset, prepare_stratified_splits, preprocess_features  # noqa: E402
from src.noise_models.noise_channels import apply_noise_channel  # noqa: E402

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
RAW_DIR = PROJECT_ROOT / "results" / "raw"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2024]
SHOT_COUNTS = [None, 512, 1024, 4096]
NOISE_RATES = [0.0, 0.005, 0.010, 0.020]
L = 2
LR = 0.08
EPOCHS = 5
MAX_TRAIN = 30
MAX_VAL = 20
CHANNEL = "depolarizing"


def build_drq_qnode_shots(n_qubits: int, n_layers: int, p: float, shots):
    """Build QNode with configurable shot count on default.mixed."""
    dev = qml.device("default.mixed", wires=n_qubits, shots=shots)

    @qml.qnode(dev)
    def circuit(x: np.ndarray, weights: np.ndarray):
        wires = list(range(n_qubits))
        for layer in range(n_layers):
            for i in range(n_qubits):
                xi = float(x[i % len(x)])
                qml.RX(xi + float(weights[layer, i, 0]), wires=i)
                qml.RY(xi + float(weights[layer, i, 1]), wires=i)
                qml.RZ(float(weights[layer, i, 2]), wires=i)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            apply_noise_channel(CHANNEL, p, wires)
        if shots is None:
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        else:
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


def train_weights_qubit(n_qubits: int, n_layers: int, X_tr, y_tr, seed: int) -> np.ndarray:
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, diff_method="backprop")
    def circuit(x, weights):
        for layer in range(n_layers):
            for i in range(n_qubits):
                xi = float(x[i % len(x)])
                qml.RX(xi + float(weights[layer, i, 0]), wires=i)
                qml.RY(xi + float(weights[layer, i, 1]), wires=i)
                qml.RZ(float(weights[layer, i, 2]), wires=i)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    rng = np.random.default_rng(seed)
    weights = rng.uniform(0.0, 2 * np.pi, (n_layers, n_qubits, 3))
    opt = qml.AdamOptimizer(stepsize=LR)

    for _ in range(EPOCHS):
        idx = rng.choice(len(X_tr), size=min(10, len(X_tr)), replace=False)
        for i in idx:
            xi, yi = X_tr[i], y_tr[i]
            label = 1.0 if yi == 1 else -1.0
            weights = opt.step(lambda w, _xi=xi, _l=label: float(np.mean(circuit(_xi, w))) * (-_l), weights)

    return weights


def predict_shots(qnode, X, weights) -> list[int]:
    preds = []
    for x in X:
        try:
            out = np.array(qnode(x, weights), dtype=float)
        except Exception:
            out = np.zeros(2)
        pred = int(np.mean(out) < 0.0)
        preds.append(pred)
    return preds


def main():
    print("=" * 60)
    print("PHASE 7 — SHOT ANALYSIS EXPERIMENT")
    print("=" * 60)

    records = []

    for ds_cfg in [{"name": "breast_cancer", "n_qubits": 4}, {"name": "moons", "n_qubits": 2}]:
        ds_name = ds_cfg["name"]
        n_qubits = ds_cfg["n_qubits"]
        print(f"\n--- Dataset: {ds_name} ---")

        for seed in SEEDS:
            X_raw, y_raw, _ = load_raw_dataset(ds_name, seed=seed)
            splits = prepare_stratified_splits(X_raw, y_raw, train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, seed=seed)
            processed = preprocess_features(splits, n_components=n_qubits, scale_to_quantum_angles=True)
            X_tr = processed["reduced"]["train"][:MAX_TRAIN]
            y_tr = processed["labels"]["train"][:MAX_TRAIN]
            X_va = processed["reduced"]["val"][:MAX_VAL]
            y_va = processed["labels"]["val"][:MAX_VAL]

            # Train once on clean qubit device
            weights = train_weights_qubit(n_qubits, L, X_tr, y_tr, seed)

            for p in NOISE_RATES:
                for shots in SHOT_COUNTS:
                    t0 = time.perf_counter()
                    qnode = build_drq_qnode_shots(n_qubits, L, p, shots)
                    preds = predict_shots(qnode, X_va, weights)
                    elapsed = time.perf_counter() - t0

                    acc = float(accuracy_score(y_va, preds))
                    bal = float(balanced_accuracy_score(y_va, preds))
                    f1 = float(f1_score(y_va, preds, average="macro", zero_division=0))

                    rec = {
                        "dataset": ds_name,
                        "n_qubits": n_qubits,
                        "seed": seed,
                        "depth_layers": L,
                        "noise_channel": CHANNEL,
                        "noise_rate": p,
                        "shots": shots if shots is not None else "exact",
                        "val_accuracy": acc,
                        "val_balanced_accuracy": bal,
                        "val_macro_f1": f1,
                        "infer_time_s": elapsed,
                    }
                    records.append(rec)
                    shots_label = "exact" if shots is None else str(shots)
                    print(f"  seed={seed} p={p:.3f} shots={shots_label:>5} | Acc={acc:.4f} F1={f1:.4f}")

    csv_path = TABLES_DIR / "shot_experiment_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"\n[Artifact] Saved: {csv_path}")

    log_path = RAW_DIR / "shot_experiment_logs.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({"n_records": len(records)}, f, indent=2)

    print("\n[DONE] Shot Experiment Completed.\n")


if __name__ == "__main__":
    main()
