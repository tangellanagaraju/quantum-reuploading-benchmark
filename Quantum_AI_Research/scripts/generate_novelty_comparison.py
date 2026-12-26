"""
Generate Novelty Comparison Matrix CSV (Task 8)
================================================
Compares our proposed Noise-Aware Adaptive Data Re-Uploading model against
the 10 closest existing research methodologies in the literature.
"""

from __future__ import annotations

import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_CSV = PROJECT_ROOT / "literature_review" / "novelty_comparison.csv"

COMPARISONS = [
    {
        "Paper / Methodology": "Pérez-Salinas et al. (2020) — Data Re-Uploading Universal Classifier",
        "Architecture": "Single- or multi-qubit PQC with interleaved data encoding and parameterized rotation gates",
        "Adaptive Mechanism": "None (Static, fixed depth L selected manually before training)",
        "Noise Awareness": "None (Evaluated strictly in noiseless simulators or ideal statevectors)",
        "Resource Constraints": "Implicit minimization of qubit count (works on 1 qubit), but ignores gate count under noise",
        "Data Re-Uploading": "Yes (Core foundation of the re-uploading theorem)",
        "Optimization Objective": "Classification loss (MSE / Cross-Entropy) without resource or noise penalties",
        "Experimental Design": "Synthetic 2D/3D datasets (Two Moons, Circles, Sphere)",
        "Classical Baselines": "None / informal reference to classical universal approximation theorem",
        "Limitations": "Deep circuits degrade catastrophically on physical noisy QPUs; no method to determine optimal L",
        "Differentiation from Our Method": "Our method adds automated noise calibration and dynamically selects depth L and entanglement to maximize trainability under physical noise.",
    },
    {
        "Paper / Methodology": "Wang et al. (2022) — QuantumNAS",
        "Architecture": "Supernet-based PQC searching sub-circuits for specific hardware qubit topologies",
        "Adaptive Mechanism": "Evolutionary search over supernet sub-architectures",
        "Noise Awareness": "Yes (Tracks physical qubit error rates from daily IBMQ calibration)",
        "Resource Constraints": "Explicit two-qubit gate budget and hardware topology constraints",
        "Data Re-Uploading": "No (Uses single-layer angle encoding U_enc(x) at circuit input)",
        "Optimization Objective": "Multi-objective: Task accuracy on noisy hardware minus gate count penalty",
        "Experimental Design": "MNIST-2, VQE (H2, LiH), simulated and real IBMQ QPUs",
        "Classical Baselines": "Simple classical CNNs on downscaled data",
        "Limitations": "Requires massive offline pre-training of supernet; does not exploit data re-uploading expressivity",
        "Differentiation from Our Method": "We operate on data re-uploading architectures using a lightweight deterministic calibration probe rather than expensive supernet training.",
    },
    {
        "Paper / Methodology": "Du et al. (2022) — Quantum Architecture Search (QAS)",
        "Architecture": "Reinforcement learning / evolutionary searched variable-depth PQC ansätze",
        "Adaptive Mechanism": "Evolutionary generator adding/pruning parameterized gate blocks",
        "Noise Awareness": "Moderate (Evaluated under depolarizing noise models)",
        "Resource Constraints": "Penalizes two-qubit CNOT counts in fitness function",
        "Data Re-Uploading": "No (Focuses on standard VQE ansätze and initial angle encoding)",
        "Optimization Objective": "Energy expectation / classification accuracy + CNOT penalty lambda * N_cnot",
        "Experimental Design": "VQE ground state chemistry and synthetic classification",
        "Classical Baselines": "Fixed hardware-efficient ansätze (no classical ML baselines)",
        "Limitations": "High computational search overhead requiring thousands of circuit evaluations during evolutionary loop",
        "Differentiation from Our Method": "Our selection is instantaneous (closed-form rule from a 3-gate noise probe) rather than a multi-hour evolutionary search.",
    },
    {
        "Paper / Methodology": "Bilkis et al. (2023) — Variable Structure Ansatz",
        "Architecture": "Dynamically growing parameterized quantum circuit",
        "Adaptive Mechanism": "Iterative greedy layer insertion based on local parameter gradient magnitudes",
        "Noise Awareness": "None (Heuristic evaluated in noiseless and shot-noise conditions)",
        "Resource Constraints": "Stops adding layers when marginal gradient gain is below threshold epsilon",
        "Data Re-Uploading": "No (Static state initialization for VQE/QAOA)",
        "Optimization Objective": "VQE Hamiltonian energy minimization",
        "Experimental Design": "Molecular ground state calculation and Max-Cut QAOA",
        "Classical Baselines": "Exact diagonalized ground state energy",
        "Limitations": "Does not account for physical device noise; greedy additions can exceed coherence time",
        "Differentiation from Our Method": "Our depth adaptation is driven by physical noise bounds rather than greedy optimization heuristics.",
    },
    {
        "Paper / Methodology": "Skolik et al. (2022) — Layerwise Learning for QNNs",
        "Architecture": "Deep parameterized quantum neural network built layer-by-layer",
        "Adaptive Mechanism": "Sequential layer addition: train layer k while freezing layers 1..k-1",
        "Noise Awareness": "Low (Demonstrated primarily to circumvent barren plateaus in noiseless circuits)",
        "Resource Constraints": "Stops when validation error stops improving",
        "Data Re-Uploading": "Partial (Can support interleaved inputs, but evaluated on initial encoding)",
        "Optimization Objective": "Classification cross-entropy loss",
        "Experimental Design": "Iris, Two Moons, Bars and Stripes datasets",
        "Classical Baselines": "Standard full-circuit gradient descent",
        "Limitations": "Accumulates substantial depth over training epochs, causing high decoherence on real QPUs",
        "Differentiation from Our Method": "We cap depth based on physical noise rate to prevent falling into Noise-Induced Barren Plateaus (NIBP).",
    },
    {
        "Paper / Methodology": "Ostaszewski et al. (2021) — Structure Optimization (Rotoselect)",
        "Architecture": "PQC with discrete rotation generator selection (RX, RY, RZ)",
        "Adaptive Mechanism": "Coordinate descent optimizing discrete gate choice and continuous angle simultaneously",
        "Noise Awareness": "Low (Tested under mild depolarizing noise)",
        "Resource Constraints": "Implicit depth reduction by choosing optimal rotation axes",
        "Data Re-Uploading": "No (Variational ansatz optimization without repeated feature injection)",
        "Optimization Objective": "Variational energy minimization",
        "Experimental Design": "VQE for H2 and LiH molecules",
        "Classical Baselines": "Standard fixed hardware-efficient ansatz",
        "Limitations": "Slow coordinate-wise gate cycling; does not address data encoding or classification scaling",
        "Differentiation from Our Method": "We adapt circuit depth L and entangling topology globally based on noise calibration, preserving unified gradient backpropagation.",
    },
    {
        "Paper / Methodology": "Zhang et al. (2022) — Differentiable QAS (DQAS)",
        "Architecture": "Continuous relaxation supernet with candidate gate mixtures",
        "Adaptive Mechanism": "Gradient descent over continuous architectural architecture weights alpha",
        "Noise Awareness": "Implicit (Can evaluate loss on noisy simulator)",
        "Resource Constraints": "L1 regularization on architecture parameters alpha",
        "Data Re-Uploading": "No (Ansatz optimization for state preparation and VQE)",
        "Optimization Objective": "Fidelity / energy loss plus sparsity penalty on alpha",
        "Experimental Design": "Transverse-field Ising and Heisenberg spin chains",
        "Classical Baselines": "Exact matrix diagonalization",
        "Limitations": "Requires evaluating multi-gate supernets; vulnerable to continuous relaxation discretization errors",
        "Differentiation from Our Method": "Our noise probe provides a direct analytical depth decision, avoiding supernet simulation overhead.",
    },
    {
        "Paper / Methodology": "Sannia et al. (2023) — Noise-Resilient Variational Classifiers",
        "Architecture": "Fixed-depth variational quantum classifiers with symmetry-preserving unitaries",
        "Adaptive Mechanism": "None (Static circuit structure enforcing mathematical commutation symmetries)",
        "Noise Awareness": "Yes (Designed specifically to resist hardware noise and decoherence)",
        "Resource Constraints": "Fixed qubit and depth budget (4 qubits, 4-8 layers)",
        "Data Re-Uploading": "No (Uses standard initial angle encoding with Pauli rotations)",
        "Optimization Objective": "Classification cross-entropy with measurement error mitigation",
        "Experimental Design": "Iris, Wine, Breast Cancer on IBMQ Falcon superconducting processors",
        "Classical Baselines": "Classical SVM with RBF kernel and logistic regression",
        "Limitations": "Circuit depth is fixed; if hardware noise increases, symmetry alone cannot prevent complete signal loss",
        "Differentiation from Our Method": "We dynamically prune circuit depth L and turn off high-noise CNOT gates when noise exceeds threshold, preventing state dephasing.",
    },
    {
        "Paper / Methodology": "Alam & Ghosh (2020) — Noise-Adaptive Quantum Compilation",
        "Architecture": "Logical quantum circuit transpiled to physical hardware",
        "Adaptive Mechanism": "Compiler-level physical qubit routing and scheduling based on calibration data",
        "Noise Awareness": "High (Reads daily T1, T2, readout, and CNOT error rates)",
        "Resource Constraints": "SWAP gate insertion minimization",
        "Data Re-Uploading": "N/A (Compiles predefined static circuits)",
        "Optimization Objective": "Transpiled circuit fidelity maximization",
        "Experimental Design": "RevLib circuits, QFT, Grover search on IBMQ hardware",
        "Classical Baselines": "Standard noise-agnostic Qiskit transpiler",
        "Limitations": "Does not alter algorithm-level ansatz, layer count, or machine learning model architecture",
        "Differentiation from Our Method": "We adapt the machine learning model architecture itself (depth L, feature re-uploading, entanglement) rather than downstream post-compilation transpilation.",
    },
    {
        "Paper / Methodology": "Mari et al. (2020) — Hybrid Classical-Quantum Transfer Learning",
        "Architecture": "Deep classical feature extractor (ResNet18) coupled to a 4-qubit PQC classifier",
        "Adaptive Mechanism": "None (Classical network weights trained; quantum circuit depth statically fixed)",
        "Noise Awareness": "None (Evaluated on IBMQ hardware as an empirical demonstration without noise adaptation)",
        "Resource Constraints": "Fixed 4 qubits, 4 layers",
        "Data Re-Uploading": "No (Single angle encoding layer at interface of classical and quantum modules)",
        "Optimization Objective": "Cross-entropy image classification loss",
        "Experimental Design": "Ants vs Bees image classification (ImageNet subset)",
        "Classical Baselines": "Fully classical ResNet18 fine-tuned baseline",
        "Limitations": "Quantum layer depth fixed; no noise-awareness; classical deep backbone does almost all the feature representation",
        "Differentiation from Our Method": "Our hybrid network features adaptive quantum circuit depth and data re-uploading, and provides a parameter-matched classical comparison.",
    },
]


def write_novelty_csv():
    fieldnames = [
        "Paper / Methodology",
        "Architecture",
        "Adaptive Mechanism",
        "Noise Awareness",
        "Resource Constraints",
        "Data Re-Uploading",
        "Optimization Objective",
        "Experimental Design",
        "Classical Baselines",
        "Limitations",
        "Differentiation from Our Method",
    ]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(COMPARISONS)
    print(f"Successfully generated novelty comparison matrix at: {OUTPUT_CSV}")


if __name__ == "__main__":
    write_novelty_csv()
