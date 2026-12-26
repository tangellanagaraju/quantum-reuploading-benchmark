"""
scripts/build_phase5_notebooks.py
=================================
Builds and formats the 5 Phase 5 Jupyter Notebooks:
1. notebooks/quantum_kernel_methods.ipynb
2. notebooks/variational_quantum_classifier.ipynb
3. notebooks/hybrid_quantum_neural_network.ipynb
4. notebooks/data_reuploading_classifier.ipynb
5. notebooks/quantum_noise_benchmarking.ipynb
"""

import json
from pathlib import Path

NOTEBOOKS_DIR = Path("notebooks")
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)


def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3.10"
            },
            "orig_nbformat": 4
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }


def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")]
    }


def code_cell(code):
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [line + "\n" for line in code.strip().split("\n")]
    }


def build_all():
    # -------------------------------------------------------------------------
    # Notebook 1: Quantum Kernel Methods
    # -------------------------------------------------------------------------
    nb1_cells = [
        md_cell("""# Quantum Kernel Methods and Support Vector Machines
**Researcher:** Tangella Nagaraju
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study

---
### Scientific Background
Quantum kernel methods map classical data points $x, x' \\in \\mathbb{R}^d$ into an exponentially large Hilbert space using a quantum feature map $U(x)$:
$$|\\phi(x)\\rangle = U(x)|0^{\\otimes n}\\rangle$$
The transition fidelity between quantum states defines the quantum kernel:
$$K(x, x') = |\\langle \\phi(x) | \\phi(x') \\rangle|^2 = |\\langle 0^{\\otimes n} | U^\\dagger(x) U(x') | 0^{\\otimes n} \\rangle|^2$$
By Mercer's theorem, this fidelity metric is symmetric, unit-diagonal, and strictly positive semi-definite (PSD)."""),
        code_cell("""import sys
from pathlib import Path
sys.path.insert(0, str(Path("..").resolve()))

import numpy as np
import pennylane as qml
from src.datasets import load_raw_dataset, prepare_stratified_splits, preprocess_features
from src.quantum_models.quantum_kernel import (
    QuantumKernelClassifier,
    compute_quantum_kernel_matrix,
    verify_kernel_properties,
)
print("PennyLane version:", qml.__version__)"""),
        md_cell("""### 1. Data Preparation and Zero-Leakage Preprocessing"""),
        code_cell("""X_raw, y_raw, _ = load_raw_dataset("breast_cancer", seed=42)
splits = prepare_stratified_splits(X_raw, y_raw, 0.70, 0.15, 0.15, seed=42)
processed = preprocess_features(splits, n_components=4, scale_to_quantum_angles=True)

X_train = processed["reduced"]["train"][:30]
y_train = processed["labels"]["train"][:30]
X_val = processed["reduced"]["val"][:15]
y_val = processed["labels"]["val"][:15]
print(f"X_train shape: {X_train.shape}, y_train class distribution: {np.bincount(y_train)}")"""),
        md_cell("""### 2. Quantum Kernel Matrix Construction and Mathematical Verification
We compute the Gram matrix $K(X, X)$ using the entangled ZZ feature map:
$$U_{ZZ}(x) = \\left[ \\prod_{j < k} e^{-i (\\pi - x_j)(\\pi - x_k) Z_j Z_k} \\right] \\left[ \\prod_{j=1}^n H_j R_z(2x_j) \\right]$$"""),
        code_cell("""K_train = compute_quantum_kernel_matrix(X_train, feature_map_name="zz", n_qubits=4, reps=1)
props = verify_kernel_properties(K_train)

print(f"Gram matrix shape: {K_train.shape}")
print(f"Is Symmetric: {props['is_symmetric']}")
print(f"Unit Diagonal: {props['diag_ones']}")
print(f"Is Positive Semi-Definite: {props['is_psd']}")
print(f"Minimum Eigenvalue: {props['min_eigenvalue']:.6e}")"""),
        md_cell("""### 3. QSVM Classifier Training and Evaluation"""),
        code_cell("""qsvm = QuantumKernelClassifier(feature_map="zz", n_qubits=4, reps=1, C=1.0)
qsvm.fit(X_train, y_train)
metrics = qsvm.evaluate(X_val, y_val)

print("QSVM Evaluation Metrics:")
for k, v in metrics.items():
    print(f"  {k}: {v:.4f}")"""),
    ]
    with open(NOTEBOOKS_DIR / "quantum_kernel_methods.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb1_cells), f, indent=2)
    print("Created notebooks/quantum_kernel_methods.ipynb")

    # -------------------------------------------------------------------------
    # Notebook 2: Variational Quantum Classifier (VQC)
    # -------------------------------------------------------------------------
    nb2_cells = [
        md_cell("""# Variational Quantum Classifier (VQC)
**Researcher:** Tangella Nagaraju
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study

---
### Scientific Background
A Variational Quantum Classifier (VQC) uses a Parameterized Quantum Circuit (PQC) $U(\\theta)$ as a trainable hypothesis class:
$$|\\psi(x, \\theta)\\rangle = U(\\theta) U_{\\text{enc}}(x) |0^{\\otimes n}\\rangle$$
The expectation value of a Hermitian observable $M$ (e.g. Pauli-Z) forms the classification decision:
$$f(x, \\theta) = \\langle \\psi(x, \\theta) | M | \\psi(x, \\theta) \\rangle + b$$
Gradients are computed analytically via the **parameter-shift rule**:
$$\\frac{\\partial f}{\\partial \\theta_i} = \\frac{f(\\theta_i + \\frac{\\pi}{2}) - f(\\theta_i - \\frac{\\pi}{2})}{2}$$"""),
        code_cell("""import sys
from pathlib import Path
sys.path.insert(0, str(Path("..").resolve()))

import numpy as np
import pennylane as qml
from src.datasets import load_raw_dataset, prepare_stratified_splits, preprocess_features
from src.quantum_models.vqc import VariationalQuantumClassifier, get_vqc_resource_profile
print("PennyLane initialized.")"""),
        md_cell("""### 1. Data Preparation"""),
        code_cell("""X_raw, y_raw, _ = load_raw_dataset("breast_cancer", seed=42)
splits = prepare_stratified_splits(X_raw, y_raw, 0.70, 0.15, 0.15, seed=42)
proc = preprocess_features(splits, n_components=4, scale_to_quantum_angles=True)

X_tr = proc["reduced"]["train"][:40]
y_tr = proc["labels"]["train"][:40]
X_va = proc["reduced"]["val"][:20]
y_va = proc["labels"]["val"][:20]"""),
        md_cell("""### 2. Analytical Circuit Resource Profiling across Depths"""),
        code_cell("""for L in [1, 2, 4]:
    res = get_vqc_resource_profile(n_qubits=4, n_layers=L, entanglement="linear")
    print(f"VQC (L={L}): Total Gates={res['total_gates']}, CNOTs={res['cnot_gates']}, Depth={res['logical_depth']}, Parameters={res['trainable_parameters']}")"""),
        md_cell("""### 3. VQC Training Loop with Adam Optimizer"""),
        code_cell("""vqc = VariationalQuantumClassifier(n_qubits=4, n_layers=2, entanglement="linear", learning_rate=0.08, epochs=15, batch_size=16, seed=42)
vqc.fit(X_tr, y_tr)
val_metrics = vqc.evaluate(X_va, y_va)

print("VQC Validation Performance:")
for k, v in val_metrics.items():
    print(f"  {k}: {v:.4f}")"""),
    ]
    with open(NOTEBOOKS_DIR / "variational_quantum_classifier.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb2_cells), f, indent=2)
    print("Created notebooks/variational_quantum_classifier.ipynb")

    # -------------------------------------------------------------------------
    # Notebook 3: Hybrid Quantum Neural Networks
    # -------------------------------------------------------------------------
    nb3_cells = [
        md_cell("""# Hybrid Quantum-Classical Neural Networks (HQNN)
**Researcher:** Tangella Nagaraju
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study

---
### Scientific Background
A Hybrid Quantum-Classical Neural Network sandwiches a quantum expectation layer between classical neural network layers:
$$x \\xrightarrow{\\text{Linear}(d_{\\text{in}}, n_q)} z_{\\text{enc}} \\xrightarrow{\\text{PQC}(U(\\theta))} \\langle Z_i \\rangle \\xrightarrow{\\text{Linear}(n_q, c)} \\hat{y}$$
This architecture allows the classical pre-processor to adaptively scale input features into the optimal dynamical range of quantum rotation gates, while the classical post-processor transforms multi-qubit expectation values into class logits."""),
        code_cell("""import sys
from pathlib import Path
sys.path.insert(0, str(Path("..").resolve()))

import numpy as np
import torch
from src.datasets import load_raw_dataset, prepare_stratified_splits, preprocess_features
from src.hybrid_models.hybrid_qnn import HybridQNNModel, train_hybrid_qnn
print("PyTorch version:", torch.__version__)"""),
        md_cell("""### 1. Data Preparation"""),
        code_cell("""X_raw, y_raw, _ = load_raw_dataset("breast_cancer", seed=42)
splits = prepare_stratified_splits(X_raw, y_raw, 0.70, 0.15, 0.15, seed=42)
proc = preprocess_features(splits, n_components=4, scale_to_quantum_angles=True)

X_tr = proc["reduced"]["train"][:50]
y_tr = proc["labels"]["train"][:50]
X_va = proc["reduced"]["val"][:25]
y_va = proc["labels"]["val"][:25]"""),
        md_cell("""### 2. Model Instantiation and Parameter Accounting"""),
        code_cell("""hybrid_net = HybridQNNModel(input_dim=4, n_qubits=4, n_layers=2, output_dim=2, seed=42)
print("Hybrid Architecture Summary:")
print(hybrid_net)
param_counts = hybrid_net.count_parameters()
for k, v in param_counts.items():
    print(f"  {k}: {v}")"""),
        md_cell("""### 3. End-to-End Training and Backpropagation"""),
        code_cell("""training_results = train_hybrid_qnn(hybrid_net, X_tr, y_tr, X_va, y_va, epochs=15, batch_size=16, lr=0.03)

print("Training Complete:")
print(f"  Final Validation Accuracy: {training_results['accuracy']:.4f}")
print(f"  Final Macro F1: {training_results['macro_f1']:.4f}")
print(f"  Training Wall Time: {training_results['train_time']:.2f}s")"""),
    ]
    with open(NOTEBOOKS_DIR / "hybrid_quantum_neural_network.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb3_cells), f, indent=2)
    print("Created notebooks/hybrid_quantum_neural_network.ipynb")

    # -------------------------------------------------------------------------
    # Notebook 4: Data Re-Uploading Classifier
    # -------------------------------------------------------------------------
    nb4_cells = [
        md_cell("""# Data Re-Uploading Quantum Classifiers (Pérez-Salinas et al., 2020)
**Researcher:** Tangella Nagaraju
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study

---
### Scientific Background
In standard quantum classification, data is encoded once at the circuit input. In **Data Re-Uploading**, input features $x$ are injected repeatedly at every layer $l$:
$$U(x, \\theta) = \\prod_{l=1}^L \\left[ W_l(\\theta_l) S(x) \\right]$$
Pérez-Salinas et al. (2020) proved that a single qubit with $L$ re-uploading layers can approximate any continuous function via a truncated Fourier series:
$$f(x) = \\sum_{k=-L}^L c_k e^{i k x}$$
In multi-qubit systems with entangling layers, data re-uploading achieves high expressibility with drastically fewer qubits than standard amplitude or angle embedding."""),
        code_cell("""import sys
from pathlib import Path
sys.path.insert(0, str(Path("..").resolve()))

import numpy as np
import pennylane as qml
from src.datasets import load_raw_dataset, prepare_stratified_splits, preprocess_features
from src.quantum_models.data_reuploading import (
    build_drq_device,
    predict_drq,
    train_drq,
)
print("PennyLane Data Re-Uploading environment loaded.")"""),
        md_cell("""### 1. Data Preparation"""),
        code_cell("""X_raw, y_raw, _ = load_raw_dataset("moons", seed=42)
splits = prepare_stratified_splits(X_raw, y_raw, 0.70, 0.15, 0.15, seed=42)
proc = preprocess_features(splits, n_components=2, scale_to_quantum_angles=True)

X_tr = proc["reduced"]["train"][:40]
y_tr = proc["labels"]["train"][:40]
X_va = proc["reduced"]["val"][:20]
y_va = proc["labels"]["val"][:20]"""),
        md_cell("""### 2. Multi-Layer DRQ Optimization"""),
        code_cell("""drq_results = train_drq(X_tr, y_tr, X_va, y_va, n_qubits=2, n_layers=2, lr=0.08, epochs=15, patience=10, seed=42)

print("DRQ Optimization Complete:")
print(f"  Best Validation Accuracy: {drq_results['best_val_acc']:.4f}")
print(f"  Total Trainable Parameters: {drq_results['n_params']}")
print(f"  Approximate Circuit Depth: {drq_results['circuit_depth_approx']}")
print(f"  Training Wall Time: {drq_results['train_time_seconds']:.2f}s")"""),
    ]
    with open(NOTEBOOKS_DIR / "data_reuploading_classifier.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb4_cells), f, indent=2)
    print("Created notebooks/data_reuploading_classifier.ipynb")

    # -------------------------------------------------------------------------
    # Notebook 5: Quantum Noise Benchmarking
    # -------------------------------------------------------------------------
    nb5_cells = [
        md_cell("""# Quantum Noise Modeling and NISQ Error Benchmarking
**Researcher:** Tangella Nagaraju
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study

---
### Scientific Background
Near-term Intermediate-Scale Quantum (NISQ) devices suffer from environmental decoherence and gate infidelities. An open quantum system is governed by a trace-preserving completely positive map represented by Kraus operators $\\{E_k\\}$:
$$\\mathcal{E}(\\rho) = \\sum_k E_k \\rho E_k^\\dagger, \\quad \\sum_k E_k^\\dagger E_k = I$$
Three primary physical error channels model NISQ hardware:
1. **Depolarizing Channel:** Replaces the state with the maximally mixed state with probability $p$.
2. **Amplitude Damping:** Models energy dissipation ($T_1$ relaxation) to the $|0\\rangle$ state.
3. **Phase Damping:** Models loss of quantum phase coherence ($T_2$ dephasing) without energy change."""),
        code_cell("""import sys
from pathlib import Path
sys.path.insert(0, str(Path("..").resolve()))

import numpy as np
import pennylane as qml
from src.noise_models.noise_channels import (
    apply_noise_channel,
    create_noisy_qnode,
    verify_zero_noise_equivalence,
)
print("PennyLane mixed state simulator ready.")"""),
        md_cell("""### 1. Mathematical Verification: Zero-Noise Equivalence"""),
        code_cell("""def simple_circuit(x, wires):
    for i, w in enumerate(wires):
        qml.RY(x[i], wires=w)
    if len(wires) > 1:
        qml.CNOT(wires=[wires[0], wires[1]])

x_test = np.array([0.5, 1.2])
is_equivalent = verify_zero_noise_equivalence(simple_circuit, (x_test,), n_qubits=2)
print(f"Zero-Noise Equivalence Test (default.mixed p=0 vs default.qubit): {'PASS' if is_equivalent else 'FAIL'}")"""),
        md_cell("""### 2. Density Matrix Simulation across Noise Probabilities"""),
        code_cell("""p_rates = [0.0, 0.005, 0.01, 0.02]
weights = np.random.uniform(0, 2 * np.pi, (2, 2, 3))
x_dummy = np.array([0.5, 1.2])

for p in p_rates:
    qnode = create_noisy_qnode(simple_circuit, n_qubits=2, channel_name="depolarizing", noise_rate=p)
    expval = qnode(x_dummy)
    print(f"Depolarizing p={p:.3f} -> Expectation <Z>: {float(expval[0]):.4f}")"""),
    ]
    with open(NOTEBOOKS_DIR / "quantum_noise_benchmarking.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb5_cells), f, indent=2)
    print("Created notebooks/quantum_noise_benchmarking.ipynb")


if __name__ == "__main__":
    build_all()
