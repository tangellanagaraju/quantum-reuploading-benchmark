# Research Proposal

**Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study

**Researcher:** Tangella Nagaraju
**Programme:** M.Tech in Data Science, 2025–2027
**Department:** Computer Science and Engineering (AI & ML)
**Date:** November 2026

> **Important:** All novelty claims in this proposal are **unverified working hypotheses**
> based on abstract-level literature review of 12 verified papers. Novelty will be confirmed
> or revised after full Phase 5 literature review (40–50 papers).

---

## 1. Background

Quantum computing has entered the Noisy Intermediate-Scale Quantum (NISQ) era, characterized
by devices with 50–100 qubits that cannot support full error correction \[Preskill2018\].
Variational quantum algorithms (VQAs) and quantum neural networks (QNNs) have emerged as
the primary approach for near-term quantum machine learning (QML), combining parameterized
quantum circuits with classical optimizers in hybrid architectures \[Cerezo2022\].

Data re-uploading — the technique of encoding input features at multiple points within
a quantum circuit — has been theoretically shown to make single-qubit systems universal
function approximators \[PerezSalinas2020\]. The number of re-uploading layers determines
the richness of the Fourier frequency spectrum of the resulting model \[Schuld2021\].
Transfer learning architectures using final variational quantum circuit layers have been
demonstrated on real IBM and Rigetti hardware \[Mari2020\].

However, two fundamental problems limit practical progress:

**Problem 1 — Noise causes gradient vanishing.** McClean et al. (2018) proved that random
parameterized circuits suffer exponential gradient vanishing (barren plateaus). Wang et al.
(2021) further proved that quantum noise induces barren plateaus independently of random
initialization, particularly for deep circuits \[Wang2021\]. These noise-induced barren
plateaus (NIBPs) make deep quantum circuits untrainable on NISQ devices.

**Problem 2 — Benchmarking is unfair or incomplete.** Huang et al. (2021) demonstrated
that classical ML models often match QML models when comparisons are made on standard
datasets with proper statistical controls \[Huang2021\]. Bowles et al. (2024) showed that
out-of-the-box classical models consistently outperform QML models in systematic benchmarking,
and that entanglement removal rarely hurts performance on small tasks \[Bowles2024\].

---

## 2. Problem Statement

Data re-uploading provides a theoretically justified path to expressive quantum machine
learning, but:

1. The relationship between re-uploading depth, noise levels, and classification performance
   has **not been experimentally characterized** in the literature.
2. No prior work has implemented **adaptive selection of re-uploading depth** conditioned
   on noise level as an explicit design parameter.
3. No existing study combines both concerns: fair benchmarking (parameter-matched classical
   baselines) AND noise-level sweep across a data re-uploading architecture.
4. No unified **resource metric** that simultaneously accounts for circuit depth, two-qubit
   gate count, shot budget, and noise robustness has been formalized for QML benchmarking.

---

## 3. Research Motivation

This research is motivated by:

- The practical need for QML models that **degrade gracefully** as hardware noise increases,
  rather than failing completely.
- The scientific need to establish **honest benchmarks** that determine whether quantum
  advantage is achievable on near-term hardware for classification tasks.
- The theoretical prediction from \[Schuld2021\] and \[Wang2021\] that there exists a
  **noise-depth tradeoff** in re-uploading circuits — deeper circuits are more expressive
  but more noise-susceptible — which has not been empirically verified.
- The gap identified in adaptive circuit architecture work \[Du2022; Bilkis2023\] where
  variable-structure circuits have been applied only to chemistry optimization tasks,
  not to data re-uploading QNN classification.

---

## 4. Research Objectives

**Primary Objective:**
Investigate whether noise-aware adaptive selection of data re-uploading depth in hybrid
quantum-classical neural networks improves the tradeoff between classification performance,
noise robustness, and computational resource consumption compared to fixed-depth baselines.

**Secondary Objectives:**

1. Characterize the relationship between re-uploading depth, noise type, noise probability,
   and classification accuracy through controlled experiments.
2. Design a hybrid QC-NN architecture with an adaptive depth-selection mechanism conditioned
   on noise level.
3. Establish fair benchmarks with parameter-matched classical baselines (MLPs, RBF-SVM,
   Fourier feature classifiers).
4. Define and compute a unified **Resource Efficiency Score (RES)** metric.
5. Identify whether quantum advantage exists on the studied tasks under realistic noise conditions.

---

## 5. Research Questions

**RQ1:** How does classification accuracy of a data re-uploading QNN vary with re-uploading
depth under different noise types (depolarizing, bit-flip, phase-flip, amplitude damping,
phase damping) and noise probabilities (0.0, 0.001, 0.005, 0.01, 0.02, 0.05)?

**RQ2:** Can a noise-aware adaptive depth-selection mechanism improve the accuracy-vs-noise
robustness tradeoff compared to fixed-depth re-uploading baselines?

**RQ3:** How does the proposed noise-aware hybrid QC-NN compare to parameter-matched
classical baselines (MLP, RBF-SVM, Fourier features) on standard binary and multiclass
classification datasets?

**RQ4:** What is the relationship between circuit resource consumption (depth, two-qubit
gate count, shot budget) and classification performance under varying noise levels?

**RQ5:** Does removing entanglement from the adaptive re-uploading circuit significantly
degrade performance, and what does this reveal about the role of quantum correlations?

---

## 6. Hypotheses

**H1 (Null):** Noise-aware adaptive re-uploading depth selection does not significantly
improve classification accuracy or noise robustness compared to fixed-depth re-uploading
circuits at any studied noise level.

**H1 (Alternative):** Noise-aware adaptive re-uploading depth selection achieves higher
classification accuracy at moderate-to-high noise probabilities (p ≥ 0.01) compared to
fixed-depth re-uploading circuits with the same average resource consumption.

**H2 (Null):** Hybrid QC-NN classifiers with noise-aware adaptive re-uploading do not
outperform parameter-matched classical baselines on the studied datasets.

**H2 (Alternative):** Hybrid QC-NN classifiers with noise-aware adaptive re-uploading
achieve competitive performance with classical baselines on certain datasets, particularly
when noise probability is low (p ≤ 0.005).

> **Note:** These hypotheses will be tested through controlled simulation experiments.
> Do not assume quantum advantage. All conclusions must follow from experimental evidence.

---

## 7. Proposed Methodology

### 7.1 System Architecture Overview

```
Input Data (x)
     |
     v
[Classical Preprocessing Layer]
  (Normalize, dimension-reduce if needed)
     |
     v
[Noise Estimator / Controller]
  (Estimate noise level p from device characterization
   or use predefined noise budget)
     |
     v
[Adaptive Depth Selector]
  (Select L* re-uploading layers: more layers for lower p,
   fewer layers for higher p)
     |
     v
[Data Re-Uploading QNN Circuit]
  - L* encoding blocks: each block applies
    Ry(w*x + b) on each qubit, then entangling CNOT layer
  - Trainable parameters theta = {w, b} per layer
     |
     v
[Measurement + Classical Post-processor]
  (Expectation values -> Softmax -> Class prediction)
     |
     v
Output: class label y_hat
```

### 7.2 Data Re-Uploading Circuit Architecture

For L re-uploading layers and n qubits:

Each layer l applies:
1. **Encoding block:** RY(w_l * x_i + b_l) on qubit i, for i = 1..n
2. **Trainable rotation block:** RZ(θ_l,i) on each qubit i
3. **Entangling block:** CNOT(i, i+1) for i = 1..n-1 (linear connectivity)

Total parameters per layer: 3n (w, b, θ per qubit per layer)
Total parameters for L layers: 3nL + n_classical

### 7.3 Adaptive Depth Selection Rule (Hypothesis)

Given a noise probability estimate p, select:

```
L*(p) = max(1, L_max * exp(-alpha * p))
```

where `alpha` is a sensitivity hyperparameter tuned via cross-validation on a held-out
noise validation set. `L_max` is the maximum circuit depth allowed by the resource budget.

This selection rule is a **hypothesis** that will be tested against:
- Fixed L baselines (L=1, L=2, L=4, L=8)
- Random L selection
- Classical depth-free baselines

### 7.4 Datasets

| Dataset | Type | Classes | Features | Source |
|---------|------|---------|----------|--------|
| Iris | Multiclass | 3 | 4 | scikit-learn |
| Breast Cancer Wisconsin | Binary | 2 | 30 | scikit-learn |
| Digits (2-class subset) | Binary | 2 | 64 (PCA-reduced) | scikit-learn |
| Moons (synthetic) | Binary | 2 | 2 | scikit-learn |
| Circles (synthetic) | Binary | 2 | 2 | scikit-learn |

**Data preprocessing:** MinMax normalization to [0, π], PCA to match qubit count where needed.

### 7.5 Noise Models

Implemented via PennyLane `default.mixed` device:
- Depolarizing noise (single-parameter, most common NISQ model)
- Bit-flip noise (X errors)
- Phase-flip noise (Z errors)
- Amplitude damping (T1 relaxation)
- Phase damping (T2 dephasing)

Noise probabilities swept: p ∈ {0.0, 0.001, 0.005, 0.01, 0.02, 0.05}

### 7.6 Classical Baselines (Parameter-Matched)

For each quantum model with P parameters, include:
- MLP with P parameters (same total learnable parameters)
- RBF-SVM (C, gamma tuned by Optuna)
- Fourier feature classifier (Random Fourier Features with same dimensionality)

### 7.7 Resource Efficiency Score (Proposed Metric)

```
RES = Accuracy / (alpha_1 * Depth + alpha_2 * TwoQubitGateCount + alpha_3 * Shots)
```

where alpha_1, alpha_2, alpha_3 are normalization weights determined from the
maximum values across all compared models. This metric is a **proposed contribution**
and will be refined during experimental validation.

### 7.8 Optimization

- Optimizer: Adam (default) or SPSA for hardware experiments
- Loss: Cross-entropy
- Hyperparameter tuning: Optuna (20 trials per configuration)
- Random seed: fixed (SEED=42) for reproducibility
- Shots: 1024 (initial), 4096 (final experiments)

---

## 8. Experimental Plan

| Experiment | Description | Expected Output |
|-----------|-------------|-----------------|
| E1: Baseline noise sweep | Fixed L=2 re-uploading QNN under 5 noise types × 6 noise levels | Accuracy vs. p curves; fidelity table |
| E2: Depth sweep | L ∈ {1,2,4,8} at fixed p=0.01 and p=0.05 | Accuracy vs. L curves; depth-noise tradeoff plot |
| E3: Adaptive vs. fixed | Compare L*(p) selection vs. L=fixed across p sweep | Statistical comparison (paired t-test) |
| E4: Classical baseline comparison | QNN vs. MLP/SVM/Fourier on all datasets, noise-free | Accuracy, F1, AUC table |
| E5: Noise + classical comparison | QNN vs. classical baselines at p ∈ {0.01, 0.05} | Resource-corrected accuracy comparison |
| E6: Entanglement ablation | Remove CNOT gates; compare separable vs. entangled circuits | Role of entanglement under noise |
| E7: RES computation | Compute Resource Efficiency Score for all models | RES ranking table |

---

## 9. Evaluation Metrics

| Metric | Description | Justification |
|--------|-------------|---------------|
| Classification Accuracy | Correct predictions / total | Standard ML metric |
| F1 Score (macro) | Harmonic mean of precision and recall | Handles class imbalance |
| AUC-ROC | Area under ROC curve | Threshold-independent performance |
| State Fidelity | Bhattacharyya coefficient: Σ √(p_i * q_i)² | Measures noise-induced degradation |
| Gradient Variance | Var(∂L/∂θ) | Detects barren plateaus |
| Circuit Depth | Total gate layers | Resource metric |
| Two-Qubit Gate Count | CNOT count | Primary noise source metric |
| Shot Overhead | Measurement repetitions required | Computational resource metric |
| Resource Efficiency Score (RES) | Proposed composite metric | Novel contribution |

---

## 10. Expected Contributions (Hypothesized)

> These are **expected contributions** pending experimental validation.
> They may be revised based on actual results.

1. **Empirical characterization** of the noise-depth tradeoff in data re-uploading QNNs
   across 5 noise models and 6 noise levels — not established in prior literature.

2. **Noise-aware adaptive depth selection algorithm** for data re-uploading QNNs
   conditioned on noise level — first proposed architecture combining adaptive depth and
   data re-uploading (hypothesis pending verification).

3. **Fair benchmarking methodology** using parameter-matched classical baselines and
   standardized noise conditions — extends Bowles et al. (2024) to noisy settings.

4. **Resource Efficiency Score (RES)** — a proposed unified metric for noise-aware QML
   model comparison.

5. **Open-source reproducible experimental framework** — all experiments seeded and
   logged with MLflow; code released on GitHub.

---

## 11. Limitations

- Experiments are conducted using **classical simulation** (PennyLane, Qiskit Aer).
  Real quantum hardware experiments may reveal additional correlated noise effects
  not captured by single-parameter noise models.
- **Qubit scale:** System resources constrain experiments to 2–8 qubits statevector
  (4–6 qubits density matrix). Results may not generalize to larger systems.
- **Noise models are simplified:** Real hardware noise is non-Markovian, spatially
  correlated, and time-varying. Single-parameter Pauli channels are approximations.
- **Dataset scale:** Small standard ML datasets; conclusions about large-scale
  quantum advantage are not possible.
- **Classical simulation bias:** Noise simulation on classical hardware does not fully
  replicate the quantum state evolution under realistic hardware noise.

---

## 12. Timeline

| Phase | Task | Target |
|-------|------|--------|
| Phase 1 (complete) | Environment setup | Done |
| Phase 2 (current) | Mathematical foundations, quantum gates, entanglement, noise basics | Done |
| Phase 3 | Classical ML baseline implementations (MLP, SVM, Fourier) | Month 2 |
| Phase 4 | Fixed-depth data re-uploading QNN; Experiment E1, E2 | Month 3 |
| Phase 5 | Literature review expansion (40–50 papers) | Month 3–4 |
| Phase 6 | Adaptive depth mechanism; Experiments E3, E4 | Month 4–5 |
| Phase 7 | Full benchmarking; Experiments E5, E6, E7 | Month 5–6 |
| Phase 8 | Statistical analysis; paper writing | Month 6–8 |
| Phase 9 | Peer review and submission | Month 9–12 |

---

## 13. References

\[Preskill2018\] Preskill, J. (2018). Quantum Computing in the NISQ Era and Beyond.
*Quantum*, 2, 79. DOI: 10.22331/q-2018-08-06-79

\[McClean2018\] McClean et al. (2018). Barren Plateaus in Quantum Neural Network Training
Landscapes. *Nature Communications*, 9, 4812. DOI: 10.1038/s41467-018-07090-4

\[Havlicek2019\] Havlíček et al. (2019). Supervised Learning with Quantum-Enhanced Feature
Spaces. *Nature*, 567, 209–212. DOI: 10.1038/s41586-019-0980-2

\[PerezSalinas2020\] Pérez-Salinas et al. (2020). Data Re-Uploading for a Universal Quantum
Classifier. *Quantum*, 4, 226. DOI: 10.22331/q-2020-02-06-226

\[Mari2020\] Mari et al. (2020). Transfer Learning in Hybrid Classical-Quantum Neural
Networks. *Quantum*, 4, 340. DOI: 10.22331/q-2020-10-09-340

\[Schuld2021\] Schuld et al. (2021). Effect of Data Encoding on the Expressive Power of
Variational Quantum-Machine-Learning Models. *Physical Review A*, 103, 032430.
DOI: 10.1103/PhysRevA.103.032430

\[Wang2021\] Wang et al. (2021). Noise-Induced Barren Plateaus in Variational Quantum
Algorithms. *Nature Communications*, 12, 6961. DOI: 10.1038/s41467-021-27045-6

\[Huang2021\] Huang et al. (2021). Power of Data in Quantum Machine Learning.
*Nature Communications*, 12, 2631. DOI: 10.1038/s41467-021-22539-9

\[Cerezo2022\] Cerezo et al. (2022). Challenges and Opportunities in Quantum Machine
Learning. *Nature Computational Science*, 2, 567–576. DOI: 10.1038/s43588-022-00311-3

\[Du2022\] Du et al. (2022). Quantum Circuit Architecture Search for Variational Quantum
Algorithms. *npj Quantum Information*, 8, 62. DOI: 10.1038/s41534-022-00570-y

\[Bilkis2023\] Bilkis et al. (2023). A Semi-Agnostic Ansatz with Variable Structure for
Variational Quantum Algorithms. *Quantum Machine Intelligence*, 5, 43.
DOI: 10.1007/s42484-023-00132-1

\[Bowles2024\] Bowles et al. (2024). Better Than Classical? The Subtle Art of Benchmarking
Quantum Machine Learning Models. *arXiv preprint*. DOI: 10.48550/arXiv.2403.07059
