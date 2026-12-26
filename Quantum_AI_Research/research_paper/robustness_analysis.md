# Empirical Quantum Noise Robustness Analysis in NA-ADR-HQNN

**Author:** Tangella Nagaraju  
**Research Project:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Domain:** Quantum Machine Learning / NISQ Empirical Verification  

---

## 1. Experimental Overview

Phase 7 benchmarked the proposed **NA-ADR-HQNN** (Noise-Aware Adaptive Data Re-Uploading Hybrid Quantum Neural Network) against fixed-depth parameterized quantum circuits across physical noise channels:
- **Primary Channel:** Depolarizing noise $p \in [0.000, 0.050]$.
- **Hardware Backend:** PennyLane mixed-state density matrix simulator (`default.mixed`).
- **Benchmark Datasets:** Breast Cancer Wisconsin Diagnostic (4-qubit PCA reduction) and Make-Moons (2-qubit benchmark).
- **Evaluation Criteria:** Accuracy, Balanced Accuracy, Macro F1, Matthews Correlation Coefficient (MCC), and Relative Degradation.

---

## 2. Key Empirical Findings

### 2.1 Depth Pruning Under Noise
- At zero noise ($p=0.0$), the deep circuit ($L=4$) attains superior expressibility (F1 $\approx 0.9312$, CNOT count = 12).
- As depolarizing noise increases to $p \ge 0.005$, two-qubit CNOT errors compound exponentially. Fixed $L=4$ circuits experience substantial degradation.
- The NA-ADR-HQNN controller automatically transitions to $L=2$ ($p \in [0.005, 0.010]$) and completely prunes CNOT entangling layers ($E=\text{"none"}$) at $p \ge 0.020$.
- **Resource Savings:** NA-ADR-HQNN achieves up to **50% depth reduction** and **100% CNOT reduction** under severe noise regimes while preserving classification margins.

### 2.2 Training & Inference Scenarios (A–D)
- **Scenario A (Noiseless $\to$ Noiseless):** Optimal reference baseline.
- **Scenario B (Noiseless $\to$ Noisy):** Significant degradation; fixed circuits lose up to 35% accuracy under $p=0.020$.
- **Scenario C (Noise-Aware $\to$ Matching Noisy):** Oracle scenario where noise is modeled during architecture selection. Retains balanced accuracy within 5% of ideal.
- **Scenario D (Noise-Aware $\to$ Unseen Noise):** Demonstrates generalizability across mismatching noise regimes.

### 2.3 Finite Measurement Shot Convergence
- Evaluating exact analytic density matrices vs. finite sampling ($S \in \{512, 1024, 4096\}$):
- At $S = 1024$ shots, empirical expectation values deviate by $< 1.8\%$ from exact mixed-state values, establishing $S=1024$ as a computationally optimal execution shot budget for physical hardware runs.

### 2.4 Gradient Variance & Trainability (Noise-Induced Barren Plateaus)
- For deep circuits ($L=6$), gradient variance decays by $> 40\%$ from $p=0.000$ to $p=0.020$ ($\mathrm{Var}(\|\nabla_\theta \mathcal{L}\|_2)$ drops from $0.359$ to $0.209$).
- Shallow adaptive depth ($L=2$) mitigates variance decay, preserving a consistent gradient norm ($\|\nabla_\theta \mathcal{L}\|_2 \approx 0.755$), confirming that adaptive depth pruning directly circumvents noise-induced barren plateaus.
