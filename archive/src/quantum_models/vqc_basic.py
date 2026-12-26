"""
src/quantum_models/vqc_basic.py
================================
Basic Variational Quantum Classifier (VQC) — QML Baseline
----------------------------------------------------------

This implements a standard fixed-depth VQC using PennyLane:
- Angle encoding: RY(x_i) on each qubit (single-layer, no re-uploading)
- Variational block: RY(theta) + CNOT entanglement (hardware-efficient ansatz)
- Measurement: Pauli-Z expectation on qubit 0 → sigmoid → binary prediction

Scientific purpose
------------------
This is the *standard* QML baseline — a VQC without data re-uploading.
Comparing it to the data-reuploading QNN isolates the effect of re-uploading.
Comparing both to classical models measures genuine quantum advantage (if any).

References
----------
Havlíček et al. (2019) "Supervised learning with quantum-enhanced feature spaces"
Schuld & Perez-Salinas (2021) "Effect of data encoding on the expressive power"
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pennylane as qml

SEED = 42
np.random.default_rng(SEED)


def build_vqc_device(n_qubits: int, shots: int | None = None) -> qml.Device:
    """Create a PennyLane device for VQC simulation.

    Parameters
    ----------
    n_qubits : int
    shots : int or None — None uses statevector (exact); int uses sampling

    Returns
    -------
    PennyLane device
    """
    if shots is None:
        return qml.device("default.qubit", wires=n_qubits)
    return qml.device("default.qubit", wires=n_qubits, shots=shots)


def vqc_circuit(
    x: np.ndarray,
    weights: np.ndarray,
    n_qubits: int,
    n_layers: int,
    dev: qml.Device,
) -> float:
    """Return the expectation value of PauliZ on qubit 0.

    Circuit structure
    -----------------
    1. Data encoding: RY(x_i) for each qubit i  (angle encoding, one layer)
    2. For each variational layer l:
       a. RY(weights[l, i]) on each qubit i
       b. CNOT chain: qubit i → qubit (i+1) % n_qubits (entanglement)
    3. Measurement: <Z>_0

    Parameters
    ----------
    x : ndarray, shape (n_qubits,) — single data sample in [0, π]
    weights : ndarray, shape (n_layers, n_qubits)
    n_qubits, n_layers : int
    dev : PennyLane device

    Returns
    -------
    float — expectation value in [-1, 1]
    """

    @qml.qnode(dev, interface="numpy")
    def circuit() -> float:
        # --- Encoding ---
        for i in range(n_qubits):
            qml.RY(float(x[i]), wires=i)

        # --- Variational layers ---
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(float(weights[layer, i]), wires=i)
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i + 1) % n_qubits])

        return qml.expval(qml.PauliZ(0))

    return float(circuit())


def predict_vqc(
    X: np.ndarray,
    weights: np.ndarray,
    n_qubits: int,
    n_layers: int,
    dev: qml.Device,
    threshold: float = 0.0,
) -> np.ndarray:
    """Predict binary labels for a dataset using a VQC.

    Parameters
    ----------
    X : ndarray, shape (N, n_qubits)
    weights : ndarray, shape (n_layers, n_qubits)
    n_qubits, n_layers : int
    dev : PennyLane device
    threshold : float — expval threshold for class boundary (default 0.0)

    Returns
    -------
    ndarray of shape (N,) with values in {0, 1}
    """
    preds = []
    for x in X:
        expval = vqc_circuit(x, weights, n_qubits, n_layers, dev)
        preds.append(1 if expval >= threshold else 0)
    return np.array(preds)


def train_vqc(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_qubits: int = 4,
    n_layers: int = 3,
    lr: float = 0.1,
    epochs: int = 60,
    patience: int = 15,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train a basic VQC using gradient descent (parameter-shift rule).

    Loss: Mean Squared Error on {-1, +1} labels.

    Parameters
    ----------
    X_train, y_train : training data (y in {0, 1})
    X_val, y_val     : validation data
    n_qubits         : must equal X_train.shape[1]
    n_layers, lr, epochs, patience : training hyperparameters
    seed : int

    Returns
    -------
    dict: weights, train_losses, val_losses, best_val_acc, epochs_run,
          train_time_seconds, n_params, circuit_depth_approx
    """
    rng = np.random.default_rng(seed)
    weights = rng.uniform(-np.pi, np.pi, size=(n_layers, n_qubits))

    dev = build_vqc_device(n_qubits)

    # Map labels {0,1} → {-1,+1} for MSE loss with expval
    y_tr_pm = 2 * y_train.astype(float) - 1.0
    2 * y_val.astype(float) - 1.0

    def _loss(w: np.ndarray) -> float:
        total = 0.0
        for x, label in zip(X_train, y_tr_pm, strict=False):
            ev = vqc_circuit(x, w.reshape(n_layers, n_qubits), n_qubits, n_layers, dev)
            total += (ev - label) ** 2
        return total / len(y_train)

    def _val_acc(w: np.ndarray) -> float:
        preds = predict_vqc(X_val, w.reshape(n_layers, n_qubits), n_qubits, n_layers, dev)
        return float(np.mean(preds == y_val))

    # --- Numerical gradient via parameter-shift rule ---
    def _grad(w: np.ndarray) -> np.ndarray:
        g = np.zeros_like(w)
        for idx in range(len(w)):
            w_plus = w.copy()
            w_minus = w.copy()
            w_plus[idx] += np.pi / 2
            w_minus[idx] -= np.pi / 2
            g[idx] = (_loss(w_plus) - _loss(w_minus)) / 2.0
        return g

    t0 = time.perf_counter()
    w_flat = weights.flatten()
    train_losses, val_losses = [], []
    best_val_acc = 0.0
    best_w = w_flat.copy()
    no_improve = 0

    for epoch in range(epochs):
        g = _grad(w_flat)
        w_flat -= lr * g

        loss = _loss(w_flat)
        va = _val_acc(w_flat)
        train_losses.append(loss)
        val_losses.append(1.0 - va)

        if va > best_val_acc:
            best_val_acc = va
            best_w = w_flat.copy()
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  VQC epoch {epoch:3d}/{epochs}  loss={loss:.4f}  val_acc={va:.4f}")

        if no_improve >= patience:
            print(f"  VQC early stop at epoch {epoch}")
            break

    time.perf_counter() - t0
    best_weights = best_w.reshape(n_layers, n_qubits)

    # Approx circuit depth: encoding(1) + layers*(1 rot + 1 CNOT) = 1 + 2*n_layers
    circuit_depth_approx = 1 + 2 * n_layers

    return {
        "weights": best_weights,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_acc": best_val_acc,
        "epochs_run": len(train_losses),
        "train_time_seconds": time.perf_counter() - t0,
        "n_params": n_layers * n_qubits,
        "circuit_depth_approx": circuit_depth_approx,
        "n_qubits": n_qubits,
        "n_layers": n_layers,
    }
