"""
src/training/trainer.py
========================
Unified training utilities for classical baselines.

Provides:
- train_mlp()       : PyTorch MLP training loop with early stopping
- evaluate()        : accuracy, F1, precision, recall on any sklearn-API model
- compute_metrics() : dict of classification metrics from predictions
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

SEED = 42
torch.manual_seed(SEED)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = "binary",
) -> dict[str, float]:
    """Compute classification metrics.

    Parameters
    ----------
    y_true, y_pred : ndarray of integer labels
    average : str — 'binary' for 2-class, 'macro' for multi-class

    Returns
    -------
    dict: accuracy, f1, precision, recall
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
    }


def evaluate(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    average: str = "binary",
) -> dict[str, float]:
    """Evaluate any sklearn-API model (has .predict()).

    Parameters
    ----------
    model : object with .predict(X)
    X : ndarray, shape (N, F)
    y : ndarray, shape (N,)

    Returns
    -------
    dict of metrics
    """
    y_pred = model.predict(X)
    return compute_metrics(y, y_pred, average=average)


# ---------------------------------------------------------------------------
# PyTorch MLP Training Loop
# ---------------------------------------------------------------------------


def train_mlp(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    lr: float = 1e-2,
    epochs: int = 200,
    batch_size: int = 32,
    patience: int = 20,
    verbose: bool = False,
) -> dict[str, Any]:
    """Train an MLP with Adam + early stopping.

    Parameters
    ----------
    model : nn.Module (MLP)
    X_train, y_train : training arrays
    X_val, y_val : validation arrays
    lr : learning rate
    epochs : maximum epochs
    batch_size : mini-batch size
    patience : early stopping patience (epochs without val improvement)
    verbose : print progress

    Returns
    -------
    dict: trained model, train_losses, val_losses, best_val_acc, epochs_run,
          train_time_seconds
    """
    t0 = time.perf_counter()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Convert to tensors
    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.long)
    X_v = torch.tensor(X_val, dtype=torch.float32)
    y_v = torch.tensor(y_val, dtype=torch.long)

    n = len(y_tr)
    train_losses, val_losses = [], []
    best_val_acc = 0.0
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n, batch_size):
            idx = perm[start: start + batch_size]
            xb, yb = X_tr[idx], y_tr[idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_train_loss = epoch_loss / max(n_batches, 1)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_v)
            val_loss = criterion(val_logits, y_v).item()
            val_preds = val_logits.argmax(dim=1).numpy()
            val_acc = float(accuracy_score(y_val, val_preds))

        val_losses.append(val_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
            print(
                f"  Epoch {epoch:4d}/{epochs}  "
                f"train_loss={avg_train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
            )

        if no_improve >= patience:
            if verbose:
                print(f"  Early stop at epoch {epoch}")
            break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    train_time = time.perf_counter() - t0

    return {
        "model": model,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_acc": best_val_acc,
        "epochs_run": len(train_losses),
        "train_time_seconds": train_time,
    }
