"""src/adaptive_circuits/adaptive_qnn.py
======================================
Noise-Aware Adaptive Data Re-Uploading QNN (NA-ADR-HQNN)
--------------------------------------------------------
Researcher: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical NNs
"""

from __future__ import annotations

import time

import numpy as np
import pennylane as qml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.optimization.controller import NoiseAwareController
from src.optimization.resource_optimizer import (
    ResourceBudget,
)

SEED = 42


def get_adaptive_circuit_profile(
    n_qubits: int,
    depth: int,
    entanglement: str,
) -> dict[str, int]:
    """Calculates exact circuit depth, gate counts, and parameter counts."""
    rotations = 3 * n_qubits * depth
    if entanglement == "none" or n_qubits <= 1:
        cnots = 0
        cnot_depth = 0
    elif entanglement == "linear":
        cnots = (n_qubits - 1) * depth
        cnot_depth = 2 if n_qubits > 2 else 1
    elif entanglement == "circular":
        cnots = n_qubits * depth
        cnot_depth = 3 if n_qubits > 2 else 1
    else:
        cnots = 0
        cnot_depth = 0

    total_gates = rotations + cnots
    circuit_depth = (3 + cnot_depth) * depth
    trainable_params = rotations + n_qubits + 1  # weights + meas_weights + bias

    return {
        "n_qubits": n_qubits,
        "depth": depth,
        "circuit_depth": circuit_depth,
        "cnot_gates": cnots,
        "rotation_gates": rotations,
        "total_gates": total_gates,
        "trainable_parameters": trainable_params,
    }


class NoiseAwareAdaptiveDRQ:
    """Noise-Aware Adaptive Data Re-Uploading Classifier (NA-ADR-HQNN).

    Dynamically contracts circuit depth L, prunes CNOT entanglement under high noise,
    contracts rotation angles via alpha(p) = max(0.1, 1 - 0.5*p), and aggregates
    signals via multi-qubit ensemble pooling.
    """

    def __init__(
        self,
        n_qubits: int = 4,
        depth: int | None = None,
        entanglement: str = "auto",
        noise_rate: float = 0.0,
        noise_channel: str = "depolarizing",
        angle_scaling: float | None = None,
        budget: ResourceBudget | None = None,
        epochs: int = 25,
        batch_size: int = 16,
        learning_rate: float = 0.05,
        seed: int = SEED,
    ) -> None:
        self.n_qubits = n_qubits
        self.noise_rate = float(noise_rate)
        self.noise_channel = noise_channel
        self.budget = budget or ResourceBudget()
        self.controller = NoiseAwareController(budget=self.budget)
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = learning_rate
        self.seed = seed

        # Adaptive Depth Selection
        if depth is not None:
            self.depth = depth
            self.is_adaptive_depth = False
        else:
            self.depth = self.controller.get_noise_adaptive_depth(self.noise_rate)
            self.is_adaptive_depth = True

        # Adaptive Entanglement Selection
        if entanglement != "auto":
            self.entanglement = entanglement
            self.is_adaptive_entanglement = False
        else:
            self.entanglement = self.controller.get_noise_adaptive_entanglement(self.noise_rate)
            self.is_adaptive_entanglement = True

        # Angle Contraction Factor
        if angle_scaling is not None:
            self.alpha = float(angle_scaling)
        else:
            self.alpha = self.controller.compute_angle_scaling(self.noise_rate)

        # Resource Accounting
        self.resources = get_adaptive_circuit_profile(
            n_qubits=self.n_qubits,
            depth=self.depth,
            entanglement=self.entanglement,
        )

        # Initialize Parameters
        rng = np.random.default_rng(self.seed)
        self.weights = rng.uniform(-np.pi, np.pi, size=(self.depth, self.n_qubits, 3))
        self.meas_weights = np.ones(self.n_qubits) / float(self.n_qubits)
        self.bias = 0.0

        # Build QNodes: train on statevector with backprop; evaluate on mixed-state if noisy
        self.train_qnode = self._build_train_qnode()
        self.eval_qnode = self._build_eval_qnode()
        self.qnode = self.eval_qnode
        self.history: dict[str, list[float]] = {"train_loss": [], "val_acc": []}
        self.train_time = 0.0
        self.infer_time = 0.0

    def _build_train_qnode(self):
        """Constructs an ideal statevector QNode for fast backpropagation training."""
        dev = qml.device("default.qubit", wires=self.n_qubits)
        alpha = self.alpha
        entangle = self.entanglement
        n_q = self.n_qubits
        n_l = self.depth

        @qml.qnode(dev, interface="autograd", diff_method="backprop")
        def circuit(x: np.ndarray, w: np.ndarray):
            for l_idx in range(n_l):
                for i in range(n_q):
                    xi = x[i % len(x)]
                    qml.RX(alpha * xi + w[l_idx, i, 0], wires=i)
                    qml.RY(alpha * xi + w[l_idx, i, 1], wires=i)
                    qml.RZ(w[l_idx, i, 2], wires=i)

                if entangle == "linear" and n_q > 1:
                    for i in range(n_q - 1):
                        qml.CNOT(wires=[i, i + 1])
                elif entangle == "circular" and n_q > 1:
                    for i in range(n_q):
                        qml.CNOT(wires=[i, (i + 1) % n_q])

            obs = qml.Hamiltonian([1.0 / n_q] * n_q, [qml.PauliZ(i) for i in range(n_q)])
            return qml.expval(obs)

        return circuit

    def _build_eval_qnode(self):
        """Constructs QNode for inference under physical Kraus noise channels."""
        if self.noise_rate > 0.0:
            dev = qml.device("default.mixed", wires=self.n_qubits)
        else:
            dev = qml.device("default.qubit", wires=self.n_qubits)

        alpha = self.alpha
        entangle = self.entanglement
        n_q = self.n_qubits
        n_l = self.depth
        p = self.noise_rate
        channel = self.noise_channel

        @qml.qnode(dev)
        def circuit(x: np.ndarray, w: np.ndarray):
            for l_idx in range(n_l):
                for i in range(n_q):
                    xi = x[i % len(x)]
                    qml.RX(alpha * xi + w[l_idx, i, 0], wires=i)
                    qml.RY(alpha * xi + w[l_idx, i, 1], wires=i)
                    qml.RZ(w[l_idx, i, 2], wires=i)

                    if p > 0.0:
                        if channel == "depolarizing":
                            qml.DepolarizingChannel(p, wires=i)
                        elif channel == "amplitude_damping":
                            qml.AmplitudeDamping(p, wires=i)
                        elif channel == "phase_damping":
                            qml.PhaseDamping(p, wires=i)
                        elif channel == "bit_flip":
                            qml.BitFlip(p, wires=i)
                        elif channel == "phase_flip":
                            qml.PhaseFlip(p, wires=i)

                if entangle == "linear" and n_q > 1:
                    for i in range(n_q - 1):
                        qml.CNOT(wires=[i, i + 1])
                        if p > 0.0:
                            qml.DepolarizingChannel(p, wires=i)
                            qml.DepolarizingChannel(p, wires=i + 1)
                elif entangle == "circular" and n_q > 1:
                    for i in range(n_q):
                        qml.CNOT(wires=[i, (i + 1) % n_q])
                        if p > 0.0:
                            qml.DepolarizingChannel(p, wires=i)
                            qml.DepolarizingChannel(p, wires=(i + 1) % n_q)

            obs = qml.Hamiltonian([1.0 / n_q] * n_q, [qml.PauliZ(i) for i in range(n_q)])
            return qml.expval(obs)

        return circuit

    def forward_sample(self, x: np.ndarray, weights: np.ndarray) -> float:
        """Forward pass for a single input: ensemble Pauli-Z expectation."""
        return float(self.eval_qnode(x, weights))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Computes class probabilities via sigmoid."""
        probs = []
        for x in X:
            ev = self.forward_sample(x, self.weights)
            p1 = 1.0 / (1.0 + np.exp(-np.clip(2.0 * ev, -15.0, 15.0)))
            probs.append([1.0 - p1, p1])
        return np.array(probs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts binary classification labels."""
        probs = self.predict_proba(X)
        return (probs[:, 1] >= 0.5).astype(int)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> NoiseAwareAdaptiveDRQ:
        """Trains variational rotation parameters using mini-batch Adam optimization."""
        t0 = time.perf_counter()
        opt = qml.AdamOptimizer(stepsize=self.lr)

        w = np.copy(self.weights)
        n_samples = len(X_train)
        y_pm = (2 * y_train - 1).astype(float)  # map {0, 1} to {-1, +1}
        w_pnp = qml.numpy.array(w, requires_grad=True)

        def _cost(weights_param, x_batch, y_batch):
            loss = 0.0
            for xi, yi in zip(x_batch, y_batch, strict=False):
                ev = self.train_qnode(xi, weights_param)
                loss = loss + (ev - yi) ** 2
            return loss / len(x_batch)

        best_val_loss = float("inf")
        best_w = np.copy(w)

        for ep in range(self.epochs):
            perm = np.random.default_rng(self.seed + ep).permutation(n_samples)
            X_shuf = X_train[perm]
            y_shuf = y_pm[perm]

            ep_losses = []
            for i in range(0, n_samples, self.batch_size):
                xb = X_shuf[i : i + self.batch_size]
                yb = y_shuf[i : i + self.batch_size]

                w_pnp, step_loss = opt.step_and_cost(
                    lambda w_p, _x=xb, _y=yb: _cost(w_p, _x, _y),
                    w_pnp,
                )
                ep_losses.append(float(step_loss))

            avg_loss = float(np.mean(ep_losses))
            self.history["train_loss"].append(avg_loss)
            if avg_loss < best_val_loss:
                best_val_loss = avg_loss
                best_w = np.copy(w_pnp)

        self.weights = np.asarray(best_w)
        self.train_time = time.perf_counter() - t0
        return self

    def evaluate(self, X_val: np.ndarray, y_val: np.ndarray) -> dict[str, float]:
        """Evaluates out-of-sample metrics."""
        t0 = time.perf_counter()
        probs = self.predict_proba(X_val)
        self.infer_time = time.perf_counter() - t0
        preds = (probs[:, 1] >= 0.5).astype(int)

        acc = float(accuracy_score(y_val, preds))
        bal_acc = float(balanced_accuracy_score(y_val, preds))
        f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))

        # Compute cross-entropy loss
        eps = 1e-12
        p1 = np.clip(probs[:, 1], eps, 1.0 - eps)
        val_loss = float(-np.mean(y_val * np.log(p1) + (1 - y_val) * np.log(1.0 - p1)))

        return {
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_f1": f1,
            "val_loss": val_loss,
            "train_time": self.train_time,
            "infer_time": self.infer_time,
            "cnot_gates": self.resources["cnot_gates"],
            "circuit_depth": self.resources["circuit_depth"],
            "total_gates": self.resources["total_gates"],
            "trainable_parameters": self.resources["trainable_parameters"],
            "selected_depth": self.depth,
            "selected_entanglement": self.entanglement,
            "angle_scaling": self.alpha,
        }
