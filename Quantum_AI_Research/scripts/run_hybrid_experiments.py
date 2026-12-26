"""
scripts/run_hybrid_experiments.py
=================================
Hybrid Quantum-Classical Neural Network Experimentation
Author: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

Executes:
1. Multi-epoch training of PennyLane + PyTorch HybridQNNModel.
2. Verification of forward pass and parameter-shift backpropagation.
3. Early stopping with validation monitoring.
4. Parameter parity comparison against classical neural network.
5. Saves results and training trajectories.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classical_models.pytorch_dnn import train_pytorch_dnn  # noqa: E402
from src.datasets import (  # noqa: E402
    load_raw_dataset,
    prepare_stratified_splits,
    preprocess_features,
)
from src.hybrid_models.hybrid_qnn import (  # noqa: E402
    HybridQNNModel,
    train_hybrid_qnn,
)

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def run_hybrid_qnn_experiments():
    print("=" * 80)
    print("Executing Hybrid Quantum-Classical Neural Network Experiments")
    print("=" * 80)

    X_raw, y_raw, _ = load_raw_dataset("breast_cancer", seed=42)
    splits = prepare_stratified_splits(X_raw, y_raw, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
    processed = preprocess_features(splits, n_components=4, scale_to_quantum_angles=True)

    X_tr = processed["reduced"]["train"][:60]
    y_tr = processed["labels"]["train"][:60]
    X_va = processed["reduced"]["val"][:30]
    y_va = processed["labels"]["val"][:30]

    rows = []

    # 1. Hybrid QNN across depths
    for L in [1, 2]:
        print(f"  Training Hybrid QNN (L={L})...")
        h_model = HybridQNNModel(input_dim=4, n_qubits=4, n_layers=L, output_dim=2, seed=42)
        res = train_hybrid_qnn(h_model, X_tr, y_tr, X_va, y_va, epochs=15, batch_size=16, lr=0.03)

        row = {
            "model_type": "Hybrid QNN",
            "layers": L,
            "classical_input_params": res["parameters"]["classical_input_params"],
            "quantum_params": res["parameters"]["quantum_params"],
            "classical_output_params": res["parameters"]["classical_output_params"],
            "total_params": res["parameters"]["total_params"],
            "val_accuracy": res["accuracy"],
            "val_balanced_accuracy": res["balanced_accuracy"],
            "val_macro_f1": res["macro_f1"],
            "train_time": res["train_time"],
        }
        rows.append(row)
        print(f"    --> Acc={res['accuracy']:.4f}, BalAcc={res['balanced_accuracy']:.4f}, F1={res['macro_f1']:.4f}, Time={res['train_time']:.2f}s")

    # 2. Classical Parameter-Matched Neural Network for comparison
    print("  Training Classical Parameter-Matched Neural Network...")
    dnn_model, hist, t_time = train_pytorch_dnn(
        X_tr, y_tr, X_va, y_va, input_dim=4, hidden_dims=(4,), epochs=30, lr=0.03, seed=42
    )
    from src.classical_models.pytorch_dnn import predict_pytorch_dnn
    preds, probs = predict_pytorch_dnn(dnn_model, X_va)
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    rows.append({
        "model_type": "Classical Matched NN",
        "layers": 1,
        "classical_input_params": 20,
        "quantum_params": 0,
        "classical_output_params": 5,
        "total_params": dnn_model.count_parameters(),
        "val_accuracy": float(accuracy_score(y_va, preds)),
        "val_balanced_accuracy": float(balanced_accuracy_score(y_va, preds)),
        "val_macro_f1": float(f1_score(y_va, preds, average="macro", zero_division=0)),
        "train_time": t_time,
    })

    out_csv = TABLES_DIR / "hybrid_qnn_benchmark.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[Artifact] Saved hybrid experiments to: {out_csv}\n")


if __name__ == "__main__":
    run_hybrid_qnn_experiments()
