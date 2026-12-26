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
import pennylane.numpy as pnp
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def create_qnn_qnode(
    n_qubits: int,
    n_layers: int,
    entanglement: str = "linear",
    rotations: tuple[str, ...] = ("RX", "RY", "RZ"),
    dev: qml.Device | None = None,
):
    """Creates a differentiable PennyLane QNode for a configurable QNN."""
    if dev is None:
        dev = qml.device("default.qubit", wires=n_qubits)

    diff_method = "backprop" if getattr(dev, "name", "") == "default.qubit" else "parameter-shift"

    @qml.qnode(dev, interface="autograd", diff_method=diff_method)
    def circuit(x: np.ndarray, weights: np.ndarray):
        # 1. Feature Encoding
        for i in range(n_qubits):
            qml.RY(x[i % len(x)], wires=i)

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

        obs = qml.Hamiltonian([1.0 / n_qubits] * n_qubits, [qml.PauliZ(i) for i in range(n_qubits)])
        return qml.expval(obs)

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
    w_pnp = pnp.array(weights, requires_grad=True)
    b_val = float(bias)
    all_weight_grads = []
    for x, y in zip(X_sample, y_sample, strict=False):
        x_pnp = pnp.array(x, requires_grad=False)
        y_pm = 2.0 * float(y) - 1.0

        def _sample_loss(w, _x=x_pnp, _y_pm=y_pm):
            pred = qnode(_x, w) + b_val
            margin = _y_pm * (2.0 * pred)
            return pnp.logaddexp(0.0, -margin)

        grad_fn = qml.grad(_sample_loss)
        gw = grad_fn(w_pnp)
        all_weight_grads.append(np.asarray(gw, dtype=float).flatten())

    grads_array = np.array(all_weight_grads) if all_weight_grads else np.empty((0,))
    if len(grads_array) > 0 and grads_array.size > 0:
        grad_magnitudes = np.linalg.norm(grads_array, axis=1)
        mean_norm = float(np.mean(grad_magnitudes))
        var_norm = float(np.var(grads_array, axis=0).mean()) if len(grads_array) > 1 else 0.0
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
        self.weights = pnp.array(rng.uniform(-np.pi, np.pi, (n_layers, n_qubits, n_rot)), requires_grad=True)
        self.bias = pnp.array(0.0, requires_grad=True)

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
        expval = self.qnode(pnp.array(x, requires_grad=False), weights)
        return float(expval) + float(bias)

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
        w_pnp = pnp.array(self.weights, requires_grad=True)
        b_pnp = pnp.array(self.bias, requires_grad=True)
        X_tr_pnp = pnp.array(X_train, requires_grad=False)
        y_tr_pm = pnp.array(2.0 * np.asarray(y_train, dtype=float) - 1.0, requires_grad=False)
        n_samples = len(X_train)

        def cost_fn(w, b, x_batch, y_pm_batch):
            loss = pnp.array(0.0)
            for xi, yi_pm in zip(x_batch, y_pm_batch, strict=False):
                pred = self.qnode(xi, w) + b
                margin = yi_pm * (2.0 * pred)
                loss = loss + pnp.logaddexp(0.0, -margin)
            return loss / len(x_batch)

        best_loss = float("inf")
        best_w = np.copy(w_pnp)
        best_b = float(b_pnp)

        for ep in range(self.epochs):
            indices = np.random.default_rng(self.seed + ep).permutation(n_samples)
            X_shuffled = X_tr_pnp[indices]
            y_shuffled = y_tr_pm[indices]

            ep_loss = 0.0
            for i in range(0, n_samples, self.batch_size):
                xb = X_shuffled[i : i + self.batch_size]
                yb = y_shuffled[i : i + self.batch_size]
                (w_pnp, b_pnp), step_loss = opt.step_and_cost(
                    lambda w, b, _xb=xb, _yb=yb: cost_fn(w, b, _xb, _yb),
                    w_pnp,
                    b_pnp,
                )
                ep_loss += float(step_loss) * len(xb)

            ep_loss /= max(n_samples, 1)
            self.history["loss"].append(float(ep_loss))
            if ep_loss < best_loss:
                best_loss = ep_loss
                best_w = np.copy(w_pnp)
                best_b = float(b_pnp)

        self.weights = pnp.array(best_w, requires_grad=True)
        self.bias = pnp.array(best_b, requires_grad=True)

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
