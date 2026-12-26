"""
src/quantum_models/qnn.py
=========================
Configurable Quantum Neural Network (QNN) & Non-Entangling Baseline
Author: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

Implements:
1. Configurable QNN with arbitrary qubit count n, depth L.
2. Entanglement topologies: 'none' (separable), 'linear', 'circular'.
3. Observable expectation pooling (single-qubit vs ensemble mean).
4. Gradient magnitude and variance logging (evaluates barren plateaus / expressibility).
5. Exact resource profiling (logical depth, rotation count, CNOT count).
"""

from __future__ import annotations

import time

import numpy as np
import pennylane as qml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def create_qnn_qnode(
    n_qubits: int,
    n_layers: int,
    entanglement: str = "linear",
    rotations: tuple[str, ...] = ("RX", "RY", "RZ"),
    dev: qml.Device | None = None,
):
    """Creates a PennyLane QNode for a configurable QNN."""
    if dev is None:
        dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, diff_method="parameter-shift")
    def circuit(x: np.ndarray, weights: np.ndarray):
        # 1. Feature Encoding
        for i in range(n_qubits):
            qml.RY(float(x[i % len(x)]), wires=i)

        # 2. Variational Layers
        for layer_idx in range(n_layers):
            for i in range(n_qubits):
                if "RX" in rotations:
                    qml.RX(weights[layer_idx, i, 0], wires=i)
                if "RY" in rotations:
                    qml.RY(weights[layer_idx, i, 1], wires=i)
                if "RZ" in rotations:
                    qml.RZ(weights[layer_idx, i, 2], wires=i)

            # Entanglement Topology
            if entanglement == "linear" and n_qubits > 1:
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
            elif entanglement == "circular" and n_qubits > 1:
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])
            # If entanglement == "none", no two-qubit gates are placed (separable circuit)

        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


def compute_gradient_statistics(
    qnode,
    weights: np.ndarray,
    bias: float,
    X_sample: np.ndarray,
    y_sample: np.ndarray,
) -> dict[str, float]:
    """Computes empirical gradient magnitude (mean norm) and gradient variance.
    Used to detect barren plateaus and quantify trainability across circuit depths.
    """
    all_weight_grads = []
    for x, y in zip(X_sample, y_sample, strict=False):
        grad_fn = qml.grad(
            lambda w, _x=x, _y=y: np.log1p(
                np.exp(-np.clip((2.0 * _y - 1.0) * (2.0 * (np.mean(qnode(_x, w)) + bias)), -15.0, 15.0))
            )
        )
        gw = grad_fn(weights)
        all_weight_grads.append(np.asarray(gw).flatten())

    grads_array = np.array(all_weight_grads)  # shape: (N_samples, N_parameters)
    if len(grads_array) > 0:
        grad_magnitudes = np.linalg.norm(grads_array, axis=1)
        mean_norm = float(np.mean(grad_magnitudes))
        var_norm = float(np.var(grads_array)) if len(grads_array) > 1 else 0.0
        max_norm = float(np.max(grad_magnitudes))
        min_norm = float(np.min(grad_magnitudes))
    else:
        mean_norm = 0.0
        var_norm = 0.0
        max_norm = 0.0
        min_norm = 0.0

    return {
        "mean_grad_norm": mean_norm,
        "grad_variance": var_norm,
        "max_grad_norm": max_norm,
        "min_grad_norm": min_norm,
    }


def get_qnn_resource_profile(
    n_qubits: int,
    n_layers: int,
    entanglement: str = "linear",
    rotations: tuple[str, ...] = ("RX", "RY", "RZ"),
) -> dict[str, int]:
    """Computes exact analytical circuit resources for a QNN."""
    n_rot_per_qubit = len(rotations)
    n_rotation_gates = n_layers * n_qubits * n_rot_per_qubit

    if entanglement == "linear":
        n_cnots = n_layers * max(0, n_qubits - 1)
    elif entanglement == "circular":
        n_cnots = n_layers * n_qubits
    else:  # none
        n_cnots = 0

    total_gates = n_qubits + n_rotation_gates + n_cnots
    depth = 1 + n_layers * (n_rot_per_qubit + (1 if n_cnots > 0 else 0))
    params = n_layers * n_qubits * n_rot_per_qubit

    return {
        "n_qubits": n_qubits,
        "n_layers": n_layers,
        "entanglement": entanglement,
        "trainable_parameters": params,
        "rotation_gates": n_rotation_gates,
        "cnot_gates": n_cnots,
        "total_gates": total_gates,
        "logical_depth": depth,
    }


class ConfigurableQNN:
    """Configurable Quantum Neural Network supporting separable and entangling topologies."""

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        entanglement: str = "linear",
        rotations: tuple[str, ...] = ("RX", "RY", "RZ"),
        learning_rate: float = 0.05,
        epochs: int = 30,
        batch_size: int = 16,
        seed: int = 42,
    ) -> None:
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.entanglement = entanglement
        self.rotations = rotations
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        rng = np.random.default_rng(seed)
        n_rot = len(rotations)
        self.weights = rng.uniform(0, 2 * np.pi, (n_layers, n_qubits, n_rot))
        self.bias = 0.0

        self.qnode = create_qnn_qnode(
            n_qubits=n_qubits,
            n_layers=n_layers,
            entanglement=entanglement,
            rotations=rotations,
        )

        self.history: dict[str, list[float]] = {
            "loss": [],
            "mean_grad_norm": [],
            "grad_variance": [],
        }

    def _predict_raw(self, x: np.ndarray, weights: np.ndarray, bias: float) -> float:
        expvals = self.qnode(x, weights)
        return float(np.mean(expvals) + bias)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = []
        for x in X:
            logit = self._predict_raw(x, self.weights, self.bias)
            prob = 1.0 / (1.0 + np.exp(-np.clip(logit * 2.0, -15.0, 15.0)))
            probs.append([1.0 - prob, prob])
        return np.array(probs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs[:, 1] >= 0.5).astype(int)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> ConfigurableQNN:
        t0 = time.perf_counter()
        opt = qml.AdamOptimizer(stepsize=self.learning_rate)
        params = (self.weights, self.bias)
        n_samples = len(X_train)

        def cost_fn(w, b, x_batch, y_batch):
            loss = 0.0
            for xi, yi in zip(x_batch, y_batch, strict=False):
                expvals = self.qnode(xi, w)
                pred = np.mean(expvals) + b
                margin = (2.0 * yi - 1.0) * (2.0 * pred)
                loss += np.log1p(np.exp(-np.clip(margin, -15.0, 15.0)))
            return loss / len(x_batch)

        for ep in range(self.epochs):
            indices = np.random.default_rng(self.seed + ep).permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            ep_loss = 0.0
            for i in range(0, n_samples, self.batch_size):
                xb = X_shuffled[i : i + self.batch_size]
                yb = y_shuffled[i : i + self.batch_size]
                params, step_loss = opt.step_and_cost(
                    lambda p, _xb=xb, _yb=yb: cost_fn(p[0], p[1], _xb, _yb),
                    params,
                )
                ep_loss += step_loss * len(xb)

            ep_loss /= n_samples
            self.weights, self.bias = params
            self.history["loss"].append(float(ep_loss))

        # Compute post-training gradient statistics on training subset
        sample_size = min(20, n_samples)
        grad_stats = compute_gradient_statistics(
            self.qnode,
            self.weights,
            self.bias,
            X_train[:sample_size],
            y_train[:sample_size],
        )
        self.gradient_statistics = grad_stats

        self.train_time = time.perf_counter() - t0
        return self

    def evaluate(self, X_val: np.ndarray, y_val: np.ndarray) -> dict[str, float]:
        t0 = time.perf_counter()
        preds = self.predict(X_val)
        infer_time = time.perf_counter() - t0

        return {
            "accuracy": float(accuracy_score(y_val, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y_val, preds)),
            "macro_f1": float(f1_score(y_val, preds, average="macro", zero_division=0)),
            "train_time": getattr(self, "train_time", 0.0),
            "infer_time": infer_time,
            "mean_grad_norm": self.gradient_statistics["mean_grad_norm"],
            "grad_variance": self.gradient_statistics["grad_variance"],
        }
