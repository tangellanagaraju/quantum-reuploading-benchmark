"""
Phase 3 — Task 4: Replication and Depth Study of Pérez-Salinas et al. (2020)
=============================================================================
Reference:
Pérez-Salinas et al., "Data re-uploading for a universal quantum classifier",
Quantum 4, 226 (2020). DOI: 10.22331/q-2020-02-06-226

Implementation details:
- Dataset: Two Moons (binary, non-linear classification)
- Encoding: Angle encoding via arbitrary single-qubit rotations U(x, theta) = RZ(w2) RY(x1 + w1) RX(x0 + w0)
- Entanglement: Nearest-neighbour CNOT rings across qubits
- Depths studied: L in {1, 2, 4, 6} layers
- Optimizer: Adam / gradient descent via parameter-shift rule
- Metrics: Loss, Validation accuracy, Balanced accuracy, F1-score, Gate count, Parameters, Training time
- Visualizations: Learning curves and 2D decision boundary grids across depths
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

# Setup matplotlib and paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "results" / "logs" / ".mplconfig"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pennylane as qml  # noqa: E402
from sklearn.datasets import make_moons  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

SEED = 42
np.random.seed(SEED)

FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
RAW_DIR = PROJECT_ROOT / "results" / "raw"

for d in (FIGURES_DIR, TABLES_DIR, RAW_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Dataset Generation
# ---------------------------------------------------------------------------
def generate_moons_data(n_samples: int = 150, noise: float = 0.15):
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=SEED)
    # Scale to [0, pi]
    X_scaled = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0)) * np.pi
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y, test_size=0.33, stratify=y, random_state=SEED
    )
    return X_train, X_val, y_train, y_val


# ---------------------------------------------------------------------------
# 2. Pérez-Salinas 2020 Data Re-Uploading Architecture
# ---------------------------------------------------------------------------
def build_classifier(n_qubits: int, n_layers: int):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(x, weights):
        for layer_idx in range(n_layers):
            for i in range(n_qubits):
                # Universal single-qubit rotation with interleaved data and parameters
                qml.RX(x[0] + weights[layer_idx, i, 0], wires=i)
                qml.RY(x[1] + weights[layer_idx, i, 1], wires=i)
                qml.RZ(weights[layer_idx, i, 2], wires=i)
            # Entangling layer if multi-qubit
            if n_qubits > 1:
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])
        return qml.expval(qml.PauliZ(0))

    return circuit


# ---------------------------------------------------------------------------
# 3. Model Training & Evaluation
# ---------------------------------------------------------------------------
def train_and_evaluate(n_qubits: int, n_layers: int, X_train, y_train, X_val, y_val, epochs: int = 40):
    circuit = build_classifier(n_qubits, n_layers)
    n_params = n_layers * n_qubits * 3
    # Gate counts: per layer = n_qubits * 3 single-qubit rotations + n_qubits CNOTs
    single_qubit_gates = n_layers * n_qubits * 3
    two_qubit_gates = n_layers * n_qubits if n_qubits > 1 else 0
    total_gate_count = single_qubit_gates + two_qubit_gates

    # Initialize weights
    init_weights = qml.numpy.array(
        np.random.uniform(-np.pi, np.pi, (n_layers, n_qubits, 3)), requires_grad=True
    )

    y_train_pm = 2 * y_train - 1.0

    def cost(w):
        loss = 0.0
        for x, y_true in zip(X_train, y_train_pm, strict=False):
            pred = circuit(x, w)
            loss += (pred - y_true) ** 2
        return loss / len(X_train)

    opt = qml.AdamOptimizer(stepsize=0.1)
    weights = init_weights
    losses = []

    t0 = time.perf_counter()
    for _epoch in range(epochs):
        weights, loss_val = opt.step_and_cost(cost, weights)
        losses.append(float(loss_val))

    training_time = time.perf_counter() - t0

    # Predictions
    val_preds = []
    for x in X_val:
        expval = circuit(x, weights)
        val_preds.append(1 if expval >= 0.0 else 0)
    val_preds = np.array(val_preds)

    val_acc = float(np.mean(val_preds == y_val))
    bal_acc = float(balanced_accuracy_score(y_val, val_preds))
    f1 = float(f1_score(y_val, val_preds, average="binary"))

    return {
        "n_layers": n_layers,
        "n_qubits": n_qubits,
        "n_params": n_params,
        "single_qubit_gates": single_qubit_gates,
        "two_qubit_gates": two_qubit_gates,
        "total_gates": total_gate_count,
        "training_time_s": round(training_time, 2),
        "final_train_loss": round(losses[-1], 4),
        "val_accuracy": round(val_acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "f1_score": round(f1, 4),
        "losses": losses,
        "weights": weights,
        "circuit_fn": circuit,
    }


# ---------------------------------------------------------------------------
# 4. Main Experiment Runner & Visualizations
# ---------------------------------------------------------------------------
def run_experiment():
    print("=" * 70)
    print("Phase 3 — Task 4: Data Re-Uploading Depth Study (Pérez-Salinas et al. 2020)")
    print("=" * 70)

    X_train, X_val, y_train, y_val = generate_moons_data(n_samples=120)
    print(f"Data ready: {len(X_train)} train, {len(X_val)} validation samples.")

    depths = [1, 2, 4, 6]
    n_qubits = 2
    results = []

    for d in depths:
        print(f"\nTraining DRQ with Depth L = {d} layers ...")
        res = train_and_evaluate(n_qubits, d, X_train, y_train, X_val, y_val, epochs=35)
        print(
            f"  L={d}: Val Acc={res['val_accuracy']:.4f} | "
            f"Balanced Acc={res['balanced_accuracy']:.4f} | "
            f"F1={res['f1_score']:.4f} | Gates={res['total_gates']} | Time={res['training_time_s']}s"
        )
        results.append(res)

    # Save Results Table
    csv_path = TABLES_DIR / "task4_drq_depth_study.csv"
    fieldnames = [
        "n_layers",
        "n_qubits",
        "n_params",
        "single_qubit_gates",
        "two_qubit_gates",
        "total_gates",
        "final_train_loss",
        "val_accuracy",
        "balanced_accuracy",
        "f1_score",
        "training_time_s",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {k: r[k] for k in fieldnames}
            writer.writerow(row)
    print(f"\n[Artifact] Results CSV saved to: {csv_path}")

    # Plot 1: Learning Curves
    fig_loss, ax_loss = plt.subplots(figsize=(8, 5))
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]
    for r, col in zip(results, colors, strict=False):
        ax_loss.plot(r["losses"], label=f"L = {r['n_layers']} layers (Acc: {r['val_accuracy']:.2f})", color=col, lw=2)
    ax_loss.set_xlabel("Epoch", fontsize=11)
    ax_loss.set_ylabel("MSE Loss", fontsize=11)
    ax_loss.set_title("Pérez-Salinas (2020) Data Re-Uploading: Training Loss vs. Circuit Depth", fontsize=12)
    ax_loss.legend(fontsize=9)
    ax_loss.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_loss.savefig(FIGURES_DIR / "task4_moons_learning_curves.png", dpi=300)
    fig_loss.savefig(FIGURES_DIR / "task4_moons_learning_curves.svg")
    plt.close(fig_loss)
    print(f"[Figure] Learning curves saved to: {FIGURES_DIR / 'task4_moons_learning_curves.png'}")

    # Plot 2: Decision Boundaries
    fig_db, axes = plt.subplots(1, 4, figsize=(18, 4.5), sharey=True)
    grid_x = np.linspace(-0.2, np.pi + 0.2, 40)
    grid_y = np.linspace(-0.2, np.pi + 0.2, 40)
    xx, yy = np.meshgrid(grid_x, grid_y)
    grid_points = np.c_[xx.ravel(), yy.ravel()]

    for ax, r in zip(axes, results, strict=False):
        d = r["n_layers"]
        circ = r["circuit_fn"]
        w = r["weights"]
        zz = np.array([circ(pt, w) for pt in grid_points]).reshape(xx.shape)

        # Plot contour boundary at threshold 0.0
        ax.contourf(xx, yy, zz, levels=[-10, 0, 10], alpha=0.3, colors=["#2196F3", "#F44336"])
        ax.contour(xx, yy, zz, levels=[0], colors="black", linewidths=1.5)
        # Scatter points
        ax.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1], color="#2196F3", s=25, label="Class 0")
        ax.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1], color="#F44336", s=25, label="Class 1")
        ax.set_title(f"L = {d} Layers (F1: {r['f1_score']:.3f})", fontsize=11)
        ax.set_xlabel("Feature 1 [0, π]", fontsize=9)
        if d == 1:
            ax.set_ylabel("Feature 2 [0, π]", fontsize=9)
        ax.grid(True, alpha=0.2)

    fig_db.suptitle("Decision Boundaries across Circuit Depths (Two Moons)", fontsize=13)
    plt.tight_layout()
    fig_db.savefig(FIGURES_DIR / "task4_moons_decision_boundaries.png", dpi=300)
    fig_db.savefig(FIGURES_DIR / "task4_moons_decision_boundaries.svg")
    plt.close(fig_db)
    print(f"[Figure] Decision boundaries saved to: {FIGURES_DIR / 'task4_moons_decision_boundaries.png'}")

    print("\n✅ Task 4 completed successfully.")


if __name__ == "__main__":
    run_experiment()
