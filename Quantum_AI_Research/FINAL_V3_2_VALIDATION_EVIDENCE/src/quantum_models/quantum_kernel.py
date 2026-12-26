"""
src/quantum_models/quantum_kernel.py
===================================
Fidelity-Based Quantum Kernel & Quantum Support Vector Machine (QSVM)
Author: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

Implements:
1. State overlap fidelity kernel: K(x_1, x_2) = |<psi(x_1)|psi(x_2)>|^2 = |<0| U^dagger(x_2) U(x_1) |0>|^2
2. Projected / adjoint quantum circuit for symmetric kernel evaluation.
3. Positive semi-definite (PSD) and symmetry validation.
4. Quantum Support Vector Classifier (QSVM) using scikit-learn precomputed kernel.
5. Benchmark comparisons against Linear SVM, RBF SVM, and Polynomial SVM.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pennylane as qml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.svm import SVC

from src.quantum_models.feature_maps import (
    angle_embedding_circuit,
    z_feature_map_circuit,
    zz_feature_map_circuit,
)


def build_kernel_circuit(feature_map_name: str, n_qubits: int, reps: int = 1):
    """Builds a PennyLane QNode computing state overlap fidelity |<0| U^dag(x_2) U(x_1) |0>|^2."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def kernel_eval(x1: np.ndarray, x2: np.ndarray):
        wires = list(range(n_qubits))

        # Forward embedding U(x1)
        if feature_map_name == "angle":
            angle_embedding_circuit(x1, wires, rotation="Y")
        elif feature_map_name == "z":
            z_feature_map_circuit(x1, wires, reps=reps)
        elif feature_map_name == "zz":
            zz_feature_map_circuit(x1, wires, reps=reps)
        else:
            angle_embedding_circuit(x1, wires, rotation="Y")

        # Adjoint embedding U^dagger(x2)
        if feature_map_name == "angle":
            qml.adjoint(angle_embedding_circuit)(x2, wires, rotation="Y")
        elif feature_map_name == "z":
            qml.adjoint(z_feature_map_circuit)(x2, wires, reps=reps)
        elif feature_map_name == "zz":
            qml.adjoint(zz_feature_map_circuit)(x2, wires, reps=reps)
        else:
            qml.adjoint(angle_embedding_circuit)(x2, wires, rotation="Y")

        # Projector onto |00...0><00...0|
        return qml.probs(wires=wires)

    return kernel_eval


def compute_quantum_kernel_matrix(
    X1: np.ndarray,
    X2: np.ndarray | None = None,
    feature_map_name: str = "zz",
    n_qubits: int = 4,
    reps: int = 1,
) -> np.ndarray:
    """Computes the Gram/kernel matrix K between X1 and X2.

    If X2 is None, computes the symmetric square training Gram matrix K(X1, X1).
    Exploits symmetry K_ij = K_ji and K_ii = 1.0 to halve quantum circuit evaluations.
    """
    is_symmetric = X2 is None or np.array_equal(X1, X2)
    n1 = len(X1)
    n2 = n1 if is_symmetric else len(X2)

    kernel_circuit = build_kernel_circuit(feature_map_name, n_qubits, reps=reps)
    K = np.zeros((n1, n2), dtype=float)

    if is_symmetric:
        for i in range(n1):
            K[i, i] = 1.0
            for j in range(i + 1, n1):
                probs = kernel_circuit(X1[i], X1[j])
                val = float(probs[0])  # Probability of ground state |0...0>
                K[i, j] = val
                K[j, i] = val
    else:
        for i in range(n1):
            for j in range(n2):
                probs = kernel_circuit(X1[i], X2[j])
                K[i, j] = float(probs[0])

    return K


def verify_kernel_properties(K: np.ndarray, tol: float = 1e-5) -> dict[str, Any]:
    """Validates mathematical properties of a computed Gram matrix:
    1. Symmetry: K == K^T
    2. Diagonal unit normalization: K_ii == 1.0
    3. Positive Semi-Definiteness (PSD): all eigenvalues >= -tol
    """
    is_symmetric = bool(np.allclose(K, K.T, atol=tol))
    diag_ones = bool(np.allclose(np.diag(K), 1.0, atol=tol))

    eigenvals = np.linalg.eigvalsh(K)
    min_eig = float(np.min(eigenvals))
    is_psd = bool(min_eig >= -tol)

    return {
        "is_symmetric": is_symmetric,
        "diag_ones": diag_ones,
        "min_eigenvalue": min_eig,
        "is_psd": is_psd,
        "condition_number": float(np.max(eigenvals) / max(min_eig, 1e-12)) if min_eig > 0 else float("inf"),
    }


class QuantumKernelClassifier:
    """Quantum Support Vector Machine (QSVM) using fidelity kernel matrix."""

    def __init__(
        self,
        feature_map: str = "zz",
        n_qubits: int = 4,
        reps: int = 1,
        C: float = 1.0,
    ) -> None:
        self.feature_map = feature_map
        self.n_qubits = n_qubits
        self.reps = reps
        self.C = C
        self.clf = SVC(kernel="precomputed", C=C)
        self.X_train: np.ndarray | None = None
        self.train_time: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> QuantumKernelClassifier:
        self.X_train = np.copy(X)
        t0 = time.perf_counter()
        K_train = compute_quantum_kernel_matrix(
            self.X_train,
            feature_map_name=self.feature_map,
            n_qubits=self.n_qubits,
            reps=self.reps,
        )
        self.clf.fit(K_train, y)
        self.train_time = time.perf_counter() - t0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.X_train is None:
            raise RuntimeError("Model is not fitted.")
        K_test = compute_quantum_kernel_matrix(
            X,
            self.X_train,
            feature_map_name=self.feature_map,
            n_qubits=self.n_qubits,
            reps=self.reps,
        )
        return self.clf.predict(K_test)

    def evaluate(self, X_val: np.ndarray, y_val: np.ndarray) -> dict[str, float]:
        preds = self.predict(X_val)
        return {
            "accuracy": float(accuracy_score(y_val, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y_val, preds)),
            "macro_f1": float(f1_score(y_val, preds, average="macro", zero_division=0)),
            "train_time": self.train_time,
        }
