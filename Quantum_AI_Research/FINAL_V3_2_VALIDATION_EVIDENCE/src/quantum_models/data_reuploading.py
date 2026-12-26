"""
src/quantum_models/data_reuploading.py
========================================
Data Re-Uploading QNN — QML Baseline
--------------------------------------

Implements the Pérez-Salinas (2020) data re-uploading scheme:
"Data re-uploading for a universal quantum classifier"
https://doi.org/10.22331/q-2020-02-06-226

Key idea
--------
In standard VQC, data is encoded ONCE at the start.  In data re-uploading,
the same data features are injected AGAIN at every variational layer.
This makes each layer a universal single-qubit classifier and allows the
circuit to learn arbitrary functions via Fourier series approximation.

Circuit structure (n_qubits=4, n_layers=L)
-------------------------------------------
For layer l = 0 … L-1:
    For qubit i = 0 … n_qubits-1:
        RX(x[i] + weights[l, i, 0])   ← data + trainable parameter
        RY(x[i] + weights[l, i, 1])
        RZ(weights[l, i, 2])          ← pure trainable rotation
    CNOT chain (entanglement)
Measurement: <Z>_0

This is the standard QNN used as the basis for our adaptive extension (Phase 11).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pennylane as qml

SEED = 42
rng = np.random.default_rng(SEED)

# Weights shape: (n_layers, n_qubits, 3) — 3 rotation parameters per qubit per layer
PARAMS_PER_QUBIT_PER_LAYER = 3


_DRQ_QNODE_CACHE: dict[tuple[int, int, Any], Any] = {}


def build_drq_device(n_qubits: int) -> qml.Device:
    """Create PennyLane statevector device."""
    return qml.device("default.qubit", wires=n_qubits)


def get_drq_qnode(n_qubits: int, n_layers: int, dev: qml.Device | None = None) -> Any:
    """Retrieves or creates a cached DRQ QNode."""
    if dev is None:
        dev = build_drq_device(n_qubits)
    dev_key = getattr(dev, "short_name", "default.qubit")
    key = (n_qubits, n_layers, dev_key)
    if key not in _DRQ_QNODE_CACHE:
        @qml.qnode(dev, interface="autograd", diff_method="best")
        def _circuit(x: np.ndarray, weights: np.ndarray) -> float:
            for layer in range(n_layers):
                for i in range(n_qubits):
                    qml.RX(x[i % len(x)] + weights[layer, i, 0], wires=i)
                    qml.RY(x[i % len(x)] + weights[layer, i, 1], wires=i)
                    qml.RZ(weights[layer, i, 2], wires=i)
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])
            return qml.expval(qml.PauliZ(0))

        _DRQ_QNODE_CACHE[key] = _circuit
    return _DRQ_QNODE_CACHE[key]


def drq_circuit(
    x: np.ndarray,
    weights: np.ndarray,
    n_qubits: int,
    n_layers: int,
    dev: qml.Device,
) -> float:
    """Data re-uploading circuit — returns <Z>_0.

    Parameters
    ----------
    x : ndarray, shape (n_qubits,) — single sample in [0, π]
    weights : ndarray, shape (n_layers, n_qubits, 3)
    n_qubits, n_layers : int
    dev : PennyLane device

    Returns
    -------
    float — Pauli-Z expectation on qubit 0, in [-1, 1]
    """
    qnode = get_drq_qnode(n_qubits, n_layers, dev)
    return float(qnode(x, weights))


def predict_drq(
    X: np.ndarray,
    weights: np.ndarray,
    n_qubits: int,
    n_layers: int,
    dev: qml.Device,
    threshold: float = 0.0,
) -> np.ndarray:
    """Predict binary labels for a dataset using the DRQ circuit."""
    qnode = get_drq_qnode(n_qubits, n_layers, dev)
    preds = []
    for x in X:
        ev = float(qnode(x, weights))
        preds.append(1 if ev >= threshold else 0)
    return np.array(preds)


def train_drq(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_qubits: int = 4,
    n_layers: int = 3,
    lr: float = 0.05,
    epochs: int = 60,
    patience: int = 15,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train the data-reuploading QNN using Adam gradient descent.

    Parameters
    ----------
    X_train, y_train : training data (y in {0,1})
    X_val, y_val     : validation data
    n_qubits         : must equal X_train.shape[1]
    n_layers, lr, epochs, patience : training hyperparameters

    Returns
    -------
    dict: weights, train_losses, val_losses, best_val_acc, epochs_run,
          train_time_seconds, n_params, circuit_depth_approx
    """
    import pennylane.numpy as pnp

    rng_local = np.random.default_rng(seed)
    initial_w = rng_local.uniform(-np.pi, np.pi, size=(n_layers, n_qubits, 3))
    weights = pnp.array(initial_w, requires_grad=True)

    dev = build_drq_device(n_qubits)
    qnode = get_drq_qnode(n_qubits, n_layers, dev)

    y_tr_pm = pnp.array(2.0 * y_train.astype(float) - 1.0)
    X_tr_pnp = pnp.array(X_train, requires_grad=False)

    opt = qml.AdamOptimizer(stepsize=lr)
    batch_size = 16
    n_samples = len(X_train)

    def _cost(w: np.ndarray, x_batch: np.ndarray, y_batch: np.ndarray) -> float:
        loss = 0.0
        for xi, yi in zip(x_batch, y_batch, strict=False):
            ev = qnode(xi, w)
            loss = loss + (ev - yi) ** 2
        return loss / len(x_batch)

    def _val_acc(w: np.ndarray) -> float:
        preds = predict_drq(X_val, np.asarray(w), n_qubits, n_layers, dev)
        return float(np.mean(preds == y_val))

    t0 = time.perf_counter()
    train_losses, val_losses = [], []
    best_val_acc = 0.0
    best_w = np.copy(weights)
    no_improve = 0

    for epoch in range(epochs):
        # Mini-batch shuffle
        perm = rng_local.permutation(n_samples)
        epoch_losses = []
        for i in range(0, n_samples, batch_size):
            b_idx = perm[i : i + batch_size]
            weights, batch_loss = opt.step_and_cost(
                lambda w, _b=b_idx: _cost(w, X_tr_pnp[_b], y_tr_pm[_b]),
                weights,
            )
            epoch_losses.append(float(batch_loss))

        avg_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        va = _val_acc(weights)
        train_losses.append(avg_loss)
        val_losses.append(1.0 - va)

        if va > best_val_acc:
            best_val_acc = va
            best_w = np.copy(weights)
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  DRQ epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}  val_acc={va:.4f}")

        if no_improve >= patience:
            print(f"  DRQ early stop at epoch {epoch}")
            break

    train_time = time.perf_counter() - t0
    best_weights = np.asarray(best_w).reshape(n_layers, n_qubits, 3)

    # Approx depth: n_layers * (3 rotations + 1 CNOT layer)
    circuit_depth_approx = n_layers * (3 + 1)
    n_params = n_layers * n_qubits * PARAMS_PER_QUBIT_PER_LAYER

    return {
        "weights": best_weights,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_acc": best_val_acc,
        "epochs_run": len(train_losses),
        "train_time_seconds": train_time,
        "n_params": n_params,
        "circuit_depth_approx": circuit_depth_approx,
        "n_qubits": n_qubits,
        "n_layers": n_layers,
    }
