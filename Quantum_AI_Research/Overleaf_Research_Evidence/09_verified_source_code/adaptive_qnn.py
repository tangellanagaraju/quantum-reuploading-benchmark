"""src/adaptive_circuits/adaptive_qnn.py
======================================
Noise-Aware Adaptive Data Re-Uploading QNN (NA-ADR-HQNN)
--------------------------------------------------------
Researcher: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical NNs
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pennylane as qml
import pennylane.numpy as pnp
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef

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
        shots: int | None = None,
        logit_scale: float = 3.0,
        patience: int = 10,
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
        self.shots = shots
        self.logit_scale = float(logit_scale)
        self.patience = patience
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

        # Initialize Differentiable Parameters
        rng = np.random.default_rng(self.seed)
        self.weights = pnp.array(rng.uniform(-np.pi, np.pi, size=(self.depth, self.n_qubits, 3)), requires_grad=True)
        self.meas_weights = pnp.array(np.ones(self.n_qubits) / float(self.n_qubits), requires_grad=True)
        self.bias = pnp.array(0.0, requires_grad=True)

        # Build QNodes: train on statevector with backprop; evaluate on mixed-state if noisy
        self.train_qnode = self._build_train_qnode()
        self.eval_qnode = self._build_eval_qnode()
        self.qnode = self.eval_qnode
        self.history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}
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
            x_dim = x.shape[-1]
            for l_idx in range(n_l):
                for i in range(n_q):
                    xi = x[..., i % x_dim]
                    qml.RX(alpha * xi + w[l_idx, i, 0], wires=i)
                    qml.RY(alpha * xi + w[l_idx, i, 1], wires=i)
                    qml.RZ(w[l_idx, i, 2], wires=i)

                if entangle == "linear" and n_q > 1:
                    for i in range(n_q - 1):
                        qml.CNOT(wires=[i, i + 1])
                elif entangle == "circular" and n_q > 1:
                    for i in range(n_q):
                        qml.CNOT(wires=[i, (i + 1) % n_q])

            return [qml.expval(qml.PauliZ(i)) for i in range(n_q)]

        return circuit

    def _build_eval_qnode(self):
        """Constructs QNode for inference under physical Kraus noise channels and optional shots."""
        use_mixed = self.noise_rate > 0.0 and self.noise_channel != "none"
        dev_name = "default.mixed" if use_mixed else "default.qubit"
        if self.shots is not None:
            dev = qml.device(dev_name, wires=self.n_qubits, shots=self.shots, seed=self.seed)
        else:
            dev = qml.device(dev_name, wires=self.n_qubits)

        alpha = self.alpha
        entangle = self.entanglement
        n_q = self.n_qubits
        n_l = self.depth
        p = self.noise_rate
        channel = self.noise_channel

        def _apply_wire_noise(wire: int) -> None:
            if p <= 0.0 or channel == "none":
                return
            if channel == "depolarizing":
                qml.DepolarizingChannel(p, wires=wire)
            elif channel == "amplitude_damping":
                qml.AmplitudeDamping(p, wires=wire)
            elif channel == "phase_damping":
                qml.PhaseDamping(p, wires=wire)
            elif channel == "bit_flip":
                qml.BitFlip(p, wires=wire)
            elif channel == "phase_flip":
                qml.PhaseFlip(p, wires=wire)
            elif channel == "combined":
                qml.DepolarizingChannel(p * 0.5, wires=wire)
                qml.AmplitudeDamping(p * 0.3, wires=wire)
                qml.PhaseDamping(p * 0.2, wires=wire)

        @qml.qnode(dev)
        def circuit(x: np.ndarray, w: np.ndarray):
            x_dim = x.shape[-1]
            for l_idx in range(n_l):
                for i in range(n_q):
                    xi = x[..., i % x_dim]
                    qml.RX(alpha * xi + w[l_idx, i, 0], wires=i)
                    qml.RY(alpha * xi + w[l_idx, i, 1], wires=i)
                    qml.RZ(w[l_idx, i, 2], wires=i)
                    _apply_wire_noise(i)

                if entangle == "linear" and n_q > 1:
                    for i in range(n_q - 1):
                        qml.CNOT(wires=[i, i + 1])
                        _apply_wire_noise(i)
                        _apply_wire_noise(i + 1)
                elif entangle == "circular" and n_q > 1:
                    for i in range(n_q):
                        qml.CNOT(wires=[i, (i + 1) % n_q])
                        _apply_wire_noise(i)
                        _apply_wire_noise((i + 1) % n_q)

            return [qml.expval(qml.PauliZ(i)) for i in range(n_q)]

        return circuit

    def _normalized_meas_weights(self, mw: Any) -> Any:
        w_abs = pnp.abs(mw)
        return w_abs / (pnp.sum(w_abs) + 1e-8)

    def forward_sample(self, x: np.ndarray, weights: np.ndarray | None = None) -> float:
        """Forward pass for a single input: weighted ensemble Pauli-Z expectation."""
        w_use = self.weights if weights is None else weights
        ev_list = self.eval_qnode(np.asarray(x, dtype=float), np.asarray(w_use, dtype=float))
        mw_np = np.abs(np.asarray(self.meas_weights, dtype=float))
        mw_np = mw_np / (mw_np.sum() + 1e-8)
        return float(np.sum(np.asarray(ev_list, dtype=float) * mw_np))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Computes class probabilities via aligned scaled sigmoid(scale * (ev + bias))."""
        X_arr = np.asarray(X, dtype=float)
        b_val = float(self.bias)
        mw_np = np.abs(np.asarray(self.meas_weights, dtype=float))
        mw_np = mw_np / (mw_np.sum() + 1e-8)

        if self.shots is None and len(X_arr) > 0:
            ev_mat = np.asarray(self.eval_qnode(X_arr, np.asarray(self.weights, dtype=float)), dtype=float)
            # ev_mat shape: (n_qubits, batch) or (n_qubits,) for 1 sample
            if ev_mat.ndim == 1:
                ev_vec = np.array([float(np.sum(ev_mat * mw_np))])
            else:
                ev_vec = np.sum(ev_mat * mw_np[:, None], axis=0)
            logits = self.logit_scale * (ev_vec + b_val)
            p1 = 1.0 / (1.0 + np.exp(-np.clip(logits, -15.0, 15.0)))
            return np.column_stack([1.0 - p1, p1])

        probs = []
        for x in X_arr:
            ev = self.forward_sample(x, self.weights)
            logit = self.logit_scale * (ev + b_val)
            p1 = 1.0 / (1.0 + np.exp(-np.clip(logit, -15.0, 15.0)))
            probs.append([1.0 - p1, p1])
        return np.array(probs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts binary classification labels (1 iff prob(y=1) >= 0.5)."""
        probs = self.predict_proba(X)
        return (probs[:, 1] >= 0.5).astype(int)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> NoiseAwareAdaptiveDRQ:
        """Trains variational rotation weights, ensemble weights, and bias using Adam + BCE."""
        t0 = time.perf_counter()
        opt = qml.AdamOptimizer(stepsize=self.lr)

        w_pnp = pnp.array(self.weights, requires_grad=True)
        mw_pnp = pnp.array(self.meas_weights, requires_grad=True)
        b_pnp = pnp.array(self.bias, requires_grad=True)

        X_tr_pnp = pnp.array(X_train, requires_grad=False)
        y_pm = pnp.array(2.0 * np.asarray(y_train, dtype=float) - 1.0, requires_grad=False)
        n_samples = len(X_train)
        scale = self.logit_scale

        def _cost(weights_param, mw_param, bias_param, x_batch, y_batch):
            w_norm = self._normalized_meas_weights(mw_param)
            ev_mat = pnp.stack(self.train_qnode(x_batch, weights_param), axis=0)  # (n_q, batch)
            ev = pnp.sum(ev_mat * w_norm[:, None], axis=0)
            margin = y_batch * scale * (ev + bias_param)
            return pnp.mean(pnp.logaddexp(0.0, -margin))

        best_score = float("inf")
        best_state = (np.copy(w_pnp), np.copy(mw_pnp), float(b_pnp))
        no_improve = 0

        for ep in range(self.epochs):
            perm = np.random.default_rng(self.seed + ep).permutation(n_samples)
            X_shuf = X_tr_pnp[perm]
            y_shuf = y_pm[perm]

            ep_losses = []
            for i in range(0, n_samples, self.batch_size):
                xb = X_shuf[i : i + self.batch_size]
                yb = y_shuf[i : i + self.batch_size]

                (w_pnp, mw_pnp, b_pnp), step_loss = opt.step_and_cost(
                    lambda w_p, mw_p, b_p, _x=xb, _y=yb: _cost(w_p, mw_p, b_p, _x, _y),
                    w_pnp,
                    mw_pnp,
                    b_pnp,
                )
                ep_losses.append(float(step_loss))

            avg_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
            self.history["train_loss"].append(avg_loss)

            # Monitor validation split if provided
            if X_val is not None and y_val is not None:
                self.weights = pnp.array(w_pnp, requires_grad=True)
                self.meas_weights = pnp.array(mw_pnp, requires_grad=True)
                self.bias = pnp.array(b_pnp, requires_grad=True)
                va_metrics = self.evaluate(X_val, y_val)
                monitored = va_metrics["val_loss"]
                self.history["val_loss"].append(monitored)
                self.history["val_acc"].append(va_metrics["accuracy"])
            else:
                monitored = avg_loss

            if monitored < best_score - 1e-4:
                best_score = monitored
                best_state = (np.copy(w_pnp), np.copy(mw_pnp), float(b_pnp))
                no_improve = 0
            else:
                no_improve += 1
                if X_val is not None and no_improve >= self.patience:
                    break

        self.weights = pnp.array(best_state[0], requires_grad=True)
        self.meas_weights = pnp.array(best_state[1], requires_grad=True)
        self.bias = pnp.array(best_state[2], requires_grad=True)
        self.train_time = time.perf_counter() - t0
        return self

    def save_checkpoint(self, path: str | Path) -> Path:
        """Persist trained model weights and metadata to .npz + .json."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            weights=np.asarray(self.weights, dtype=float),
            meas_weights=np.asarray(self.meas_weights, dtype=float),
            bias=np.array([float(self.bias)], dtype=float),
            alpha=np.array([float(self.alpha)], dtype=float),
            logit_scale=np.array([float(self.logit_scale)], dtype=float),
        )
        meta = {
            "n_qubits": self.n_qubits,
            "depth": self.depth,
            "entanglement": self.entanglement,
            "noise_rate": self.noise_rate,
            "noise_channel": self.noise_channel,
            "alpha": float(self.alpha),
            "logit_scale": float(self.logit_scale),
            "seed": self.seed,
            "resources": self.resources,
        }
        p.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        noise_rate: float | None = None,
        noise_channel: str | None = None,
        shots: int | None = None,
    ) -> NoiseAwareAdaptiveDRQ:
        """Load trained checkpoint into a configured model instance."""
        p = Path(path)
        meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        data = np.load(p)
        model = cls(
            n_qubits=int(meta["n_qubits"]),
            depth=int(meta["depth"]),
            entanglement=str(meta["entanglement"]),
            noise_rate=float(meta["noise_rate"] if noise_rate is None else noise_rate),
            noise_channel=str(meta["noise_channel"] if noise_channel is None else noise_channel),
            angle_scaling=float(meta["alpha"]),
            logit_scale=float(meta.get("logit_scale", 3.0)),
            shots=shots,
            seed=int(meta["seed"]),
        )
        model.weights = pnp.array(data["weights"], requires_grad=True)
        model.meas_weights = pnp.array(data["meas_weights"], requires_grad=True)
        model.bias = pnp.array(float(data["bias"][0]), requires_grad=True)
        return model

    def evaluate(self, X_val: np.ndarray, y_val: np.ndarray) -> dict[str, float]:
        """Evaluates out-of-sample metrics."""
        t0 = time.perf_counter()
        probs = self.predict_proba(X_val)
        self.infer_time = time.perf_counter() - t0
        preds = (probs[:, 1] >= 0.5).astype(int)

        acc = float(accuracy_score(y_val, preds))
        bal_acc = float(balanced_accuracy_score(y_val, preds))
        f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
        mcc = float(matthews_corrcoef(y_val, preds))

        # Compute cross-entropy loss
        eps = 1e-12
        p1 = np.clip(probs[:, 1], eps, 1.0 - eps)
        val_loss = float(-np.mean(y_val * np.log(p1) + (1 - y_val) * np.log(1.0 - p1)))

        return {
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_f1": f1,
            "mcc": mcc,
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
