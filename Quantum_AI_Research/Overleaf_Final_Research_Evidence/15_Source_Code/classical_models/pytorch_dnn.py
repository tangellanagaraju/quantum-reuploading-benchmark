"""
src/classical_models/pytorch_dnn.py
===================================
Lightweight PyTorch Deep Neural Network Baseline with Early Stopping
Author: Tangella Nagaraju
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class PyTorchClassifier(nn.Module):
    """Configurable Multi-Layer PyTorch Neural Network."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (16, 8),
        activation: str = "relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim

        act_cls = nn.ReLU if activation.lower() == "relu" else nn.Tanh

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(act_cls())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def train_pytorch_dnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    input_dim: int,
    hidden_dims: Sequence[int] = (16, 8),
    lr: float = 0.01,
    weight_decay: float = 1e-4,
    epochs: int = 100,
    batch_size: int = 32,
    patience: int = 10,
    seed: int = 42,
) -> tuple[PyTorchClassifier, dict[str, list[float]], float]:
    """Trains PyTorch neural network with early stopping monitoring validation loss."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = PyTorchClassifier(input_dim=input_dim, hidden_dims=hidden_dims)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Convert to Tensors
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_model_weights = copy.deepcopy(model.state_dict())
    patience_counter = 0

    t0 = time.perf_counter()

    for _epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_x)

        epoch_loss /= len(X_train)
        history["train_loss"].append(epoch_loss)

        # Validation phase
        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            v_loss = criterion(val_out, y_val_t).item()
            preds = (torch.sigmoid(val_out) >= 0.5).int()
            v_acc = (preds == y_val_t.int()).float().mean().item()

        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)

        # Early stopping check
        if v_loss < best_val_loss - 1e-4:
            best_val_loss = v_loss
            best_model_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    train_time = time.perf_counter() - t0
    model.load_state_dict(best_model_weights)
    model.eval()
    return model, history, train_time


def predict_pytorch_dnn(
    model: PyTorchClassifier,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns binary class predictions and predicted probabilities."""
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X, dtype=torch.float32)
        logits = model(X_t)
        probs = torch.sigmoid(logits).numpy()
        preds = (probs >= 0.5).astype(int)
    return preds, probs
