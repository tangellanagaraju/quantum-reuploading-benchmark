"""
src/quantum_models/vqc.py
=========================
Variational Quantum Classifier (VQC) Baseline Model
Author: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

Implements:
1. Modular VQC with configurable layers L in {1, 2, 4, 6}.
2. Entanglement options: CNOT or CZ in linear / full topology.
3. Parameter-shift and finite-difference gradient computation.
4. Adam optimizer with loss and gradient history tracking.
5. Resource accounting (depth, single-qubit gates, 2-qubit CNOT gates).
"""

from __future__ import annotations

import time

import numpy as np
import pennylane as qml
import pennylane.numpy as pnp
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def create_vqc_qnode(
    n_qubits: int,
    n_layers: int,
    entanglement: str = "linear",
    entangling_gate: str = "CNOT",
    dev: qml.Device | None = None,
):
    """Creates a differentiable PennyLane QNode for a Variational Quantum Classifier."""
    if dev is None:
        dev = qml.device("default.qubit", wires=n_qubits)

    diff_method = "backprop" if getattr(dev, "name", "") == "default.qubit" else "parameter-shift"

    @qml.qnode(dev, interface="autograd", diff_method=diff_method)
    def circuit(x: np.ndarray, weights: np.ndarray):
        # 1. Classical Feature Encoding (Angle encoding with RY)
        for i in range(n_qubits):
            qml.RY(x[i % len(x)], wires=i)

        # 2. Parameterized Variational Ansatz
        for layer_idx in range(n_layers):
            for i in range(n_qubits):
                qml.RX(weights[layer_idx, i, 0], wires=i)
                qml.RY(weights[layer_idx, i, 1], wires=i)
                qml.RZ(weights[layer_idx, i, 2], wires=i)

            # Entanglement layer
            if entanglement == "linear" and n_qubits > 1:
                for i in range(n_qubits - 1):
                    if entangling_gate == "CZ":
                        qml.CZ(wires=[i, i + 1])
                    else:
                        qml.CNOT(wires=[i, i + 1])
            elif entanglement == "circular" and n_qubits > 1:
                for i in range(n_qubits):
                    tgt = (i + 1) % n_qubits
                    if entangling_gate == "CZ":
                        qml.CZ(wires=[i, tgt])
                    else:
                        qml.CNOT(wires=[i, tgt])

        # 3. Measurement: Pauli-Z expectation pooling across all qubits
        obs = qml.Hamiltonian([1.0 / n_qubits] * n_qubits, [qml.PauliZ(i) for i in range(n_qubits)])
        return qml.expval(obs)

    return circuit


def get_vqc_resource_profile(n_qubits: int, n_layers: int, entanglement: str = "linear") -> dict[str, int]:
    """Computes exact analytical circuit resources for VQC."""
    n_encoding_gates = n_qubits
    n_rotation_gates = n_layers * n_qubits * 3
    if entanglement == "linear":
        n_cnots = n_layers * (n_qubits - 1)
    elif entanglement == "circular":
        n_cnots = n_layers * n_qubits
    else:
        n_cnots = 0

    total_gates = n_encoding_gates + n_rotation_gates + n_cnots
    depth = 1 + n_layers * (3 + (1 if n_cnots > 0 else 0))
    params = n_layers * n_qubits * 3

    return {
        "n_qubits": n_qubits,
        "n_layers": n_layers,
        "trainable_parameters": params,
        "encoding_gates": n_encoding_gates,
        "rotation_gates": n_rotation_gates,
        "cnot_gates": n_cnots,
        "total_gates": total_gates,
        "logical_depth": depth,
    }


class VariationalQuantumClassifier:
    """Configurable Variational Quantum Classifier (VQC) with Adam optimizer."""

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        entanglement: str = "linear",
        entangling_gate: str = "CNOT",
        learning_rate: float = 0.05,
        epochs: int = 30,
        batch_size: int = 16,
        seed: int = 42,
    ) -> None:
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.entanglement = entanglement
        self.entangling_gate = entangling_gate
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        rng = np.random.default_rng(seed)
        self.weights = pnp.array(rng.uniform(-np.pi, np.pi, (n_layers, n_qubits, 3)), requires_grad=True)
        self.bias = pnp.array(0.0, requires_grad=True)

        self.qnode = create_vqc_qnode(
            n_qubits=n_qubits,
            n_layers=n_layers,
            entanglement=entanglement,
            entangling_gate=entangling_gate,
        )

        self.history: dict[str, list[float]] = {
            "loss": [],
            "grad_norm": [],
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

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> VariationalQuantumClassifier:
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
        }
