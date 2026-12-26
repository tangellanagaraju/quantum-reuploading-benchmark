"""
src/hybrid_models/hybrid_qnn.py
===============================
Modular Hybrid Quantum-Classical Neural Network (PennyLane + PyTorch)
Author: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

Implements:
1. PyTorch nn.Module combining classical linear layers with a PennyLane QNode.
2. Parameter-shift differentiation with PyTorch autograd bridge.
3. Configurable depth, classical preprocessing, and output projection.
4. Early stopping with validation monitoring and model checkpointing.
5. Finite gradient verification across classical and quantum parameters.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def create_hybrid_qnode(n_qubits: int, n_layers: int):
    """Creates a PennyLane QNode with torch interface."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        # 1. Feature encoding: RY rotations with batch support
        for i in range(n_qubits):
            qml.RY(inputs[..., i], wires=i)

        # 2. Variational layers
        for layer_idx in range(n_layers):
            for i in range(n_qubits):
                qml.RX(weights[layer_idx, i, 0], wires=i)
                qml.RY(weights[layer_idx, i, 1], wires=i)
                qml.RZ(weights[layer_idx, i, 2], wires=i)

            # Linear entangling CNOT chain
            if n_qubits > 1:
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])

        # Expectation values of PauliZ across all wires
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


class HybridQNNModel(nn.Module):
    """Hybrid Quantum-Classical Neural Network architecture."""

    def __init__(
        self,
        input_dim: int = 4,
        n_qubits: int = 4,
        n_layers: int = 2,
        output_dim: int = 2,
        seed: int = 42,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.input_dim = input_dim
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.output_dim = output_dim

        # Classical Input Preprocessor
        self.input_layer = nn.Linear(input_dim, n_qubits)

        # Quantum Weights: shape (n_layers, n_qubits, 3)
        self.qnode = create_hybrid_qnode(n_qubits, n_layers)
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.q_layer = qml.qnn.TorchLayer(self.qnode, weight_shapes)

        # Classical Output Classifier
        self.output_layer = nn.Linear(n_qubits, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Preprocessing & scaling into [0, pi]
        x_scaled = torch.sigmoid(self.input_layer(x)) * np.pi
        # Quantum forward evaluation
        q_out = self.q_layer(x_scaled)
        # Final classification logits
        logits = self.output_layer(q_out)
        return logits

    def count_parameters(self) -> dict[str, int]:
        c_in_params = sum(p.numel() for p in self.input_layer.parameters() if p.requires_grad)
        q_params = sum(p.numel() for p in self.q_layer.parameters() if p.requires_grad)
        c_out_params = sum(p.numel() for p in self.output_layer.parameters() if p.requires_grad)
        return {
            "classical_input_params": c_in_params,
            "quantum_params": q_params,
            "classical_output_params": c_out_params,
            "total_params": c_in_params + q_params + c_out_params,
        }


def train_hybrid_qnn(
    model: HybridQNNModel,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 0.01,
    patience: int = 8,
) -> dict[str, Any]:
    """Trains the Hybrid QNN with early stopping, validation monitoring, and finite gradient check."""
    device = torch.device("cpu")
    model.to(device)

    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.long)
    X_va_t = torch.tensor(X_val, dtype=torch.float32)
    y_va_t = torch.tensor(y_val, dtype=torch.long)

    dataset = torch.utils.data.TensorDataset(X_tr_t, y_tr_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_weights = None
    patience_counter = 0

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
    }

    t0 = time.perf_counter()

    for _epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()

            # Verify gradients are finite
            for name, param in model.named_parameters():
                if param.grad is not None:
                    assert torch.isfinite(param.grad).all(), f"Gradient overflow in {name}"

            optimizer.step()
            running_loss += loss.item() * len(xb)

        epoch_loss = running_loss / len(X_train)
        history["train_loss"].append(epoch_loss)

        # Validation phase
        model.eval()
        with torch.no_grad():
            va_logits = model(X_va_t)
            va_loss = criterion(va_logits, y_va_t).item()
            va_preds = torch.argmax(va_logits, dim=-1).numpy()
            va_acc = float(accuracy_score(y_val, va_preds))

        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        # Early stopping logic
        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    train_time = time.perf_counter() - t0

    # Final evaluation on validation set
    model.eval()
    t_inf_start = time.perf_counter()
    with torch.no_grad():
        final_logits = model(X_va_t)
        final_preds = torch.argmax(final_logits, dim=-1).numpy()
        probs = torch.softmax(final_logits, dim=-1)[:, 1].numpy()
    infer_time = time.perf_counter() - t_inf_start

    return {
        "model": model,
        "history": history,
        "train_time": train_time,
        "infer_time": infer_time,
        "accuracy": float(accuracy_score(y_val, final_preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_val, final_preds)),
        "macro_f1": float(f1_score(y_val, final_preds, average="macro", zero_division=0)),
        "probabilities": probs,
        "parameters": model.count_parameters(),
    }
