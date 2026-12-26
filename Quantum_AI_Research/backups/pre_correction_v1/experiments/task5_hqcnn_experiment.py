"""
Phase 3 — Task 5: Hybrid Quantum-Classical Neural Network (HQCNN)
===================================================================
Architecture:
  Classical Input (d=4)
  → Classical Feature Transformation (Linear(4, 4) + Tanh)
  → Quantum Angle Encoding (RX rotations on 4 qubits)
  → Parameterized Quantum Circuit (PQC with RY/RZ rotations + CNOT ring)
  → Quantum Expectation Measurements (<Z_i> on all 4 qubits)
  → Classical Output Layer (Linear(4, 1) + Sigmoid)
  → Binary Classification

Compared against a parameter-matched Classical Multi-Layer Perceptron (MLP).
Evaluated on the benchmark dataset (Wisconsin Breast Cancer, 4 PCA features).
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "results" / "logs" / ".mplconfig"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pennylane as qml  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from preprocessing.data_loader import load_processed  # noqa: E402

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
for d in (FIGURES_DIR, TABLES_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Quantum Node Definition
# ---------------------------------------------------------------------------
N_QUBITS = 4
N_PQC_LAYERS = 2
dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    """
    inputs: shape (4,) - classical angles
    weights: shape (n_layers, n_qubits, 2) - parameterized RY and RZ angles
    """
    # 1. Quantum Angle Encoding
    for i in range(N_QUBITS):
        qml.RX(inputs[i], wires=i)

    # 2. Parameterized Quantum Circuit (PQC)
    for l_idx in range(N_PQC_LAYERS):
        for i in range(N_QUBITS):
            qml.RY(weights[l_idx, i, 0], wires=i)
            qml.RZ(weights[l_idx, i, 1], wires=i)
        # Circular CNOT entanglement
        for i in range(N_QUBITS):
            qml.CNOT(wires=[i, (i + 1) % N_QUBITS])

    # 3. Quantum Expectation Value Measurements across all 4 qubits
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


# ---------------------------------------------------------------------------
# 2. Hybrid Quantum-Classical PyTorch Module
# ---------------------------------------------------------------------------
class HybridQCNN(nn.Module):
    def __init__(self, in_features: int = 4, n_qubits: int = 4, n_layers: int = 2):
        super().__init__()
        self.in_features = in_features
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Pre-processing classical linear layer: maps R^4 -> [ -pi, pi ]
        self.pre_net = nn.Sequential(
            nn.Linear(in_features, n_qubits),
            nn.Tanh(),
        )

        # Variational quantum circuit parameters
        # Shape: (n_layers, n_qubits, 2)
        init_weights = torch.randn(n_layers, n_qubits, 2, dtype=torch.float32) * 0.1
        self.q_weights = nn.Parameter(init_weights)

        # Post-processing classical output layer: maps 4 expectation values -> 1 logit
        self.post_net = nn.Linear(n_qubits, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: Classical transformation
        # Scale tanh (-1 to 1) to angle space (-pi to pi)
        phi = self.pre_net(x) * np.pi

        # Step 2: Quantum circuit evaluation per sample in batch
        batch_size = x.shape[0]
        q_outs = []
        for i in range(batch_size):
            res = quantum_circuit(phi[i], self.q_weights)
            # Stack the 4 expectation values into a 1D tensor
            q_outs.append(torch.stack(res))
        q_features = torch.stack(q_outs).to(torch.float32)  # shape (batch_size, 4)

        # Step 3: Classical classification head
        logits = self.post_net(q_features)
        return logits.squeeze(-1)


# ---------------------------------------------------------------------------
# 3. Parameter-Matched Classical Neural Network Baseline
# ---------------------------------------------------------------------------
class ClassicalNN(nn.Module):
    def __init__(self, in_features: int = 4, hidden_dim: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# 4. Training, Gradient Verification & Evaluation Helper
# ---------------------------------------------------------------------------
def train_model(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 25,
    lr: float = 0.03,
):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    val_losses = []
    grad_norms = []

    t0 = time.perf_counter()

    for _epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        # Forward pass
        logits = model(X_train)
        loss = criterion(logits, y_train)

        # Backward pass
        loss.backward()

        # Gradient verification: check gradient norm and finiteness
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2).item()
                total_norm += param_norm ** 2
                assert not torch.isnan(p.grad).any(), "NaN gradient detected!"
                assert not torch.isinf(p.grad).any(), "Inf gradient detected!"
        total_norm = total_norm ** 0.5
        grad_norms.append(total_norm)

        optimizer.step()
        train_losses.append(loss.item())

        # Validation loss
        model.eval()
        with torch.no_grad():
            v_logits = model(X_val)
            v_loss = criterion(v_logits, y_val)
            val_losses.append(v_loss.item())

    train_time = time.perf_counter() - t0

    # Final evaluation
    model.eval()
    with torch.no_grad():
        preds_prob = torch.sigmoid(model(X_val)).cpu().numpy()
        preds_binary = (preds_prob >= 0.5).astype(int)
        y_true = y_val.cpu().numpy().astype(int)

    acc = accuracy_score(y_true, preds_binary)
    bal_acc = balanced_accuracy_score(y_true, preds_binary)
    f1 = f1_score(y_true, preds_binary, zero_division=0)
    prec = precision_score(y_true, preds_binary, zero_division=0)
    rec = recall_score(y_true, preds_binary, zero_division=0)
    auc = roc_auc_score(y_true, preds_prob)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "n_params": n_params,
        "train_time_s": round(train_time, 2),
        "final_train_loss": round(train_losses[-1], 4),
        "final_val_loss": round(val_losses[-1], 4),
        "val_accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "f1_score": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "roc_auc": round(auc, 4),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "grad_norms": grad_norms,
    }


# ---------------------------------------------------------------------------
# 5. Main Execution
# ---------------------------------------------------------------------------
def run_task5_experiment():
    print("=" * 70, flush=True)
    print("Phase 3 — Task 5: Hybrid Quantum-Classical Neural Network Experiment", flush=True)
    print("=" * 70, flush=True)

    # Load Breast Cancer processed dataset (4 PCA features)
    X_train_full, y_train_full = load_processed("breast_cancer", "train")
    X_val_np, y_val_np = load_processed("breast_cancer", "val")
    X_train_np = X_train_full[:120]  # sub-sample for rapid pilot benchmarking
    y_train_np = y_train_full[:120]

    X_train_t = torch.tensor(X_train_np, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_np, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_np, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_np, dtype=torch.float32)

    print(f"Data shapes: Train={X_train_t.shape}, Val={X_val_t.shape}", flush=True)

    # 1. Train Hybrid Quantum-Classical NN
    print("\nTraining Hybrid QCNN (Pre-Linear -> 4-Qubit PQC -> Post-Linear) ...", flush=True)
    hqcnn = HybridQCNN(in_features=4, n_qubits=4, n_layers=2)
    res_hqcnn = train_model(hqcnn, X_train_t, y_train_t, X_val_t, y_val_t, epochs=25, lr=0.04)
    print(
        f"  HQCNN: Params={res_hqcnn['n_params']} | Val Acc={res_hqcnn['val_accuracy']:.4f} | "
        f"Bal Acc={res_hqcnn['balanced_accuracy']:.4f} | F1={res_hqcnn['f1_score']:.4f} | "
        f"AUC={res_hqcnn['roc_auc']:.4f} | Time={res_hqcnn['train_time_s']}s",
        flush=True,
    )

    # 2. Train Classical NN Baseline
    print("\nTraining Classical NN Baseline (Linear(4, 6) -> Tanh -> Linear(6, 1)) ...", flush=True)
    classical_net = ClassicalNN(in_features=4, hidden_dim=6)
    res_classical = train_model(classical_net, X_train_t, y_train_t, X_val_t, y_val_t, epochs=25, lr=0.04)
    print(
        f"  Classical NN: Params={res_classical['n_params']} | Val Acc={res_classical['val_accuracy']:.4f} | "
        f"Bal Acc={res_classical['balanced_accuracy']:.4f} | F1={res_classical['f1_score']:.4f} | "
        f"AUC={res_classical['roc_auc']:.4f} | Time={res_classical['train_time_s']}s",
        flush=True,
    )

    # 3. Save Comparison Table
    csv_path = TABLES_DIR / "task5_hqcnn_comparison.csv"
    rows = [
        {"Model": "Hybrid Quantum-Classical NN (HQCNN)", **res_hqcnn},
        {"Model": "Classical MLP Baseline", **res_classical},
    ]
    fieldnames = [
        "Model",
        "n_params",
        "val_accuracy",
        "balanced_accuracy",
        "f1_score",
        "precision",
        "recall",
        "roc_auc",
        "final_train_loss",
        "final_val_loss",
        "train_time_s",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"\n[Artifact] Comparison CSV saved to: {csv_path}", flush=True)

    # 4. Generate Learning & Gradient Curves Figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss Curves
    ax1.plot(res_hqcnn["train_losses"], label="HQCNN Train", color="#1976D2", lw=2)
    ax1.plot(res_hqcnn["val_losses"], label="HQCNN Val", color="#1976D2", ls="--", lw=1.5)
    ax1.plot(res_classical["train_losses"], label="Classical Train", color="#E64A19", lw=2)
    ax1.plot(res_classical["val_losses"], label="Classical Val", color="#E64A19", ls="--", lw=1.5)
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("BCE Loss", fontsize=11)
    ax1.set_title("Training & Validation Loss Convergence", fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Gradient Norm Curves (verifying non-vanishing, stable backprop gradients)
    ax2.plot(res_hqcnn["grad_norms"], label="HQCNN Gradient Norm ||g||₂", color="#1976D2", lw=2)
    ax2.plot(res_classical["grad_norms"], label="Classical Gradient Norm ||g||₂", color="#E64A19", lw=2)
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("L2 Gradient Norm", fontsize=11)
    ax2.set_title("Gradient Stability Verification (Backpropagation)", fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "task5_hqcnn_training_curves.png", dpi=300)
    fig.savefig(FIGURES_DIR / "task5_hqcnn_training_curves.svg")
    plt.close(fig)
    print(f"[Figure] Training curves saved to: {FIGURES_DIR / 'task5_hqcnn_training_curves.png'}", flush=True)

    print("\n✅ Task 5 completed successfully.", flush=True)


if __name__ == "__main__":
    run_task5_experiment()
