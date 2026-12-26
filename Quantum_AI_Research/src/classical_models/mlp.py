"""
src/classical_models/mlp.py
============================
Parameter-Matched MLP Baseline for QML Comparison
---------------------------------------------------

Scientific rationale
--------------------
When comparing quantum vs classical models, parameter count must be matched.
A 4-qubit, L-layer data-reuploading QNN with one RY gate per qubit per layer
has  4 × L  trainable parameters.  This MLP is sized to have the same number
of parameters, ensuring the comparison is fair.

Default: 4 qubits, 3 layers → 12 quantum parameters.
MLP: input_dim → hidden → output, where hidden is chosen so that
    (input_dim × hidden + hidden) + (hidden × n_classes + n_classes) ≈ n_quantum_params.

For flexibility, hidden_dim is configurable.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812


class MLP(nn.Module):
    """Feedforward MLP for binary or multi-class classification.

    Parameters
    ----------
    input_dim : int
        Number of input features (equals n_qubits in fair comparison).
    hidden_dim : int
        Number of hidden units.
    n_classes : int
        Number of output classes (2 for binary).
    dropout : float
        Dropout probability (0 to disable).
    """

    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 8,
        n_classes: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor, shape (batch, input_dim)

        Returns
        -------
        logits : Tensor, shape (batch, n_classes)
        """
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_matched_mlp(
    input_dim: int,
    n_classes: int,
    n_qubits: int,
    n_layers: int,
) -> MLP:
    """Build an MLP whose parameter count matches a data-reuploading QNN.

    A data-reuploading QNN with n_qubits qubits and n_layers layers has
    n_qubits * n_layers parameters (one RY rotation per qubit per layer).

    We solve for hidden_dim such that the MLP has approximately the same
    total parameter count:
        fc1: input_dim * h + h
        fc2: h * n_classes + n_classes
        total = h*(input_dim + n_classes + 1) + n_classes  ≈ target

    Parameters
    ----------
    input_dim, n_classes : int
    n_qubits, n_layers : int — quantum circuit dimensions to match

    Returns
    -------
    MLP instance
    """
    target = n_qubits * n_layers
    # Solve h*(input_dim + n_classes + 1) + n_classes = target
    h = max(2, (target - n_classes) // (input_dim + n_classes + 1))
    return MLP(input_dim=input_dim, hidden_dim=h, n_classes=n_classes)


def count_mlp_trainable_params(
    input_dim: int,
    hidden_layer_sizes: tuple[int, ...] = (6,),
    n_outputs: int = 1,
) -> int:
    """Computes exact trainable weights + biases for an MLP classifier."""
    dims = [int(input_dim), *[int(h) for h in hidden_layer_sizes], int(n_outputs)]
    total = 0
    for d_in, d_out in zip(dims[:-1], dims[1:], strict=False):
        total += d_in * d_out + d_out
    return total


def build_compact_mlp(
    hidden_layer_sizes: tuple[int, ...] = (6,),
    max_iter: int = 400,
    random_state: int = 42,
):
    """Builds CompactMLP baseline (renamed from ParameterMatchedNN; fixed 6-neuron hidden layer)."""
    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        max_iter=max_iter,
        random_state=random_state,
    )


def build_classical_mlp(
    input_dim: int,
    hidden_layer_sizes: tuple[int, ...] = (16, 8),
    activation: str = "relu",
    alpha: float = 0.0001,
    max_iter: int = 300,
    random_state: int = 42,
):
    """Builds standard Scikit-Learn MLPClassifier."""
    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        alpha=alpha,
        max_iter=max_iter,
        random_state=random_state,
    )


def train_mlp(clf, X_train, y_train):
    """Fits MLPClassifier on training data."""
    clf.fit(X_train, y_train)
    return clf


def predict_mlp(clf, X):
    """Returns discrete class predictions from MLPClassifier."""
    return clf.predict(X)


def count_parameters(clf) -> int:
    """Returns total weight and bias parameter count of MLPClassifier."""
    if hasattr(clf, "coefs_"):
        n_weights = sum(w.size for w in clf.coefs_)
        n_biases = sum(b.size for b in clf.intercepts_)
        return n_weights + n_biases
    elif hasattr(clf, "count_parameters"):
        return clf.count_parameters()
    return 0

