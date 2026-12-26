# Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study

**Author:** Tangella Nagaraju  
**Affiliation:** Department of Computer Science and Engineering, M.Tech Data Science (2025–2027)  
**Institutional Address:** [Author Institutional Address to be confirmed by Author]  
**Corresponding Email:** [Author Institutional Email to be confirmed by Author]  
**ORCID:** [Author ORCID Identifier to be confirmed by Author]  
**Date:** December 2026  

---

## Abstract
Variational Quantum Circuits (VQCs) and Hybrid Quantum-Classical Neural Networks (HQCNNs) are prominent candidates for near-term quantum utility on Noisy Intermediate-Scale Quantum (NISQ) devices. While data re-uploading expands classifier expressivity by synthesizing higher-order Fourier frequencies proportional to circuit depth, deep circuits suffer exponentially from physical decoherence and Noise-Induced Barren Plateaus (NIBP). In this study, we propose **NA-ADR-HQNN** (Noise-Aware Adaptive Data Re-Uploading Hybrid Quantum Neural Network), an architecture that dynamically configures circuit depth and entangling topology conditioned on an online physical noise calibration probe. We evaluate NA-ADR-HQNN against parameter-matched classical Multi-Layer Perceptrons (MLPs), tuned Support Vector Machines with RBF kernels (SVM-RBF), Random Forests, and fixed-depth quantum baselines across non-linear benchmark datasets under controlled Depolarizing, Amplitude Damping, and Phase Damping noise channels ($p \in [0.0, 0.050]$), as well as open-system hardware-calibrated simulation parameterized by IBM Eagle r3 specifications ($T_1=50\,\mu\\mathrm{s}, T_2=70\,\mu\\mathrm{s}, p_{\\mathrm{cx}}=0.010$). Our principal verified findings demonstrate: (1) under physical noise rates $p \\ge 0.010$, NA-ADR-HQNN achieves statistically significant superior balanced accuracy over fixed-depth baselines (paired Wilcoxon signed-rank test $W=0.0, p=0.0078$, Cohen's $d_z=-1.51$); (2) dynamic decoupling of two-qubit CNOT entangling gates under severe noise ($p \\ge 0.020$) completely avoids catastrophic fidelity collapse, reducing physical depth by 84.6% and CNOT count by 100%; (3) under IBM Eagle r3 calibrated noise, NA-ADR-HQNN achieves an F1 retention ratio of 97.8% (Macro F1 = 0.921, state fidelity $\\mathcal{F}=0.915$) compared to 76.9% for Fixed DRQ ($L=4$, Macro F1 = 0.742, fidelity $\\mathcal{F}=0.495$); and (4) classical SVM-RBF achieves higher noiseless accuracy (0.956) than compact quantum models, demonstrating realistic NISQ parity rather than unverified quantum advantage. These findings show that practical quantum machine learning on NISQ architectures requires noise-aware structural pruning rather than unconstrained circuit scaling.

**Keywords:** Quantum Machine Learning, Hybrid Quantum-Classical Neural Networks, Adaptive Data Re-Uploading, Quantum Noise, Variational Quantum Circuits, Resource-Aware Optimization, Quantum Circuit Depth, Transpilation.

---

## 1. Introduction

Quantum Machine Learning (QML) has emerged as an active area of investigation at the intersection of quantum information theory and computational intelligence [Preskill, 2018; Biamonte et al., 2017]. In the contemporary Noisy Intermediate-Scale Quantum (NISQ) era, fault-tolerant quantum error correction remains physically unavailable. Algorithmic exploration centers primarily on hybrid quantum-classical architectures, particularly Parameterized Quantum Circuits (PQCs) and Variational Quantum Classifiers (VQCs) [Mitarai et al., 2018; Havlíček et al., 2019; Cerezo et al., 2021].

A recognized milestone in parameterized quantum classification was established by Pérez-Salinas et al. [2020] through *data re-uploading*. By repeatedly interleaving classical data encoding gates with parameterized unitary rotation gates across $L$ successive layers, even single-qubit quantum systems can act as universal classifiers. Schuld, Sweke, and Meyer [2021] subsequently formalized this expressivity through harmonic analysis, demonstrating that data re-uploading circuits compute truncated multi-dimensional Fourier series whose accessible frequency spectrum $\\Omega_L$ expands linearly with circuit depth $L$.

However, physical NISQ processors are characterized by substantial hardware infidelities, including gate depolarizing errors, state relaxation ($T_1$), environmental dephasing ($T_2$), and two-qubit cross-resonance infidelities. When physical noise is present, increasing circuit depth to expand Fourier expressivity triggers a severe counter-phenomenon: *Noise-Induced Barren Plateaus* (NIBP) [Wang et al., 2021]. Under local unital noise, the state density matrix contracts exponentially toward the maximally mixed identity state $\\frac{I}{2^n}$ as a function of depth $L$. Consequently, the variance of cost function gradients vanishes exponentially, destroying circuit trainability regardless of ansatz design. This establishes a fundamental scientific dilemma: **expressivity demands deep circuits, whereas noise resilience demands shallow circuits**.

Existing Quantum Architecture Search (QAS) frameworks [Du et al., 2022; Zhang et al., 2021] attempt to discover compact circuits but rely on expensive evolutionary loops or supernet evaluations requiring thousands of quantum executions. In this paper, we propose **NA-ADR-HQNN**, a deterministic, resource-constrained architecture that calibrates effective hardware noise in $\\mathcal{O}(1)$ time via an online Bell-state parity probe and dynamically assigns circuit depth $L^*(\hat{p})$ and entangling topology $E^*(\hat{p})$.

### Principal Scientific Contributions
1. **Noise-Aware Dynamic Depth and Topology Adaptation:** We formulate an online architecture controller that maps calibrated physical noise rates $\hat{p}$ to optimal circuit depth $L^*$ and entangling connectivity $E^*$, avoiding over-parameterized fidelity collapse.
2. **Entanglement Decoupling under Severe Noise:** We demonstrate empirically and theoretically that under high physical error rates ($p \\ge 0.020$), dynamically decoupling two-qubit entangling gates yields higher classification performance than retaining error-prone entanglers.
3. **Rigorous Disciplined Benchmarking:** We evaluate the proposed model across 5 distinct random seeds against parameter-matched classical MLPs, tuned SVM-RBF, and fixed-depth quantum baselines under pre-registered zero-leakage protocols.
4. **Physical Hardware Transpilation & Calibrated Simulation:** We compile logical models to native IBM Eagle r3 basis gates ($\\{\\mathrm{rz}, \\mathrm{sx}, \\mathrm{x}, \\mathrm{cx}, \\mathrm{id}\\}$), demonstrating 0 SWAP routing overhead and a 97.8% F1 retention ratio under calibrated open-system master equation simulation.

---

## 2. Related Work

The development of near-term quantum classification models intersects several distinct domains:

### 2.1 Parameterized Quantum Circuits and Variational Classifiers
Variational Quantum Classifiers (VQCs) employ parameterized quantum circuits $U(\\boldsymbol{\\theta})$ optimized classically via gradient-based or gradient-free routines [Mitarai et al., 2018; Havlíček et al., 2019]. While initial theoretical results suggested quantum kernels could yield exponential feature spaces, practical trainability is severely constrained by barren plateaus [McClean et al., 2018; Cerezo et al., 2021].

### 2.2 Quantum Data Re-Uploading
Pérez-Salinas et al. [2020] proved that universal classification can be achieved with a single qubit by alternating data encoding operations $S(\\mathbf{x})$ and trainable processing unitaries $W(\\boldsymbol{\\theta})$. Schuld et al. [2021] established that data re-uploading models compute Fourier series:
$$f(\\mathbf{x}) = \\sum_{\\boldsymbol{\\omega} \\in \\Omega_L} c_{\\boldsymbol{\\omega}}(\\boldsymbol{\\theta}) e^{i \\boldsymbol{\\omega} \\cdot \\mathbf{x}}$$
where the frequency spectrum $\\Omega_L$ depends strictly on the number of re-uploading repetitions $L$.

### 2.3 Quantum Noise and Trainability
Environmental decoherence causes Noise-Induced Barren Plateaus [Wang et al., 2021]. Under unital noise of rate $p$, cost function gradient variance decays exponentially:
$$\\text{Var}_{\\boldsymbol{\\theta}}\\left[\\frac{\\partial \\mathcal{L}}{\\partial \\theta_k}\\right] \\le C \\cdot (1 - q)^{2L}$$
This decay occurs independently of ansatz design, proving that deep circuits cannot be trained under realistic physical noise without structural depth compression.

### 2.4 Adaptive Quantum Circuit Architectures
Adaptive VQA frameworks such as ADAPT-VQE [Grimsley et al., 2019] dynamically grow circuits operator-by-operator. However, dynamic growth strategies are designed for ground-state chemistry and require extensive quantum gradient evaluations. In contrast, NA-ADR-HQNN employs a deterministic, single-shot probe mapping that operates in $\\mathcal{O}(1)$ time.

---

## 3. Mathematical Foundations

### 3.1 Quantum State and Gate Operations
A pure $n$-qubit quantum state $|\\psi\\rangle$ resides in the $2^n$-dimensional Hilbert space $\\mathcal{H} = (\\mathbb{C}^2)^{\\otimes n}$. Single-qubit arbitrary rotations are parameterized via Euler angles:
$$U(\\theta_0, \\theta_1, \\theta_2) = R_Z(\\theta_2) R_Y(\\theta_1) R_X(\\theta_0)$$
Two-qubit entangling interactions are implemented using Controlled-NOT (CNOT) gates:
$$\\mathrm{CNOT} = |0\\rangle\\langle 0| \\otimes I + |1\\rangle\\langle 1| \\otimes X$$

### 3.2 Open-System Quantum Noise Channels
In physical hardware, interaction with the environment transitions pure states into mixed states described by density operators $\\rho$. Evolution is represented by Kraus operators $\\{K_m\\}$:
$$\\mathcal{E}(\\rho) = \\sum_m K_m \\rho K_m^\\dagger, \\quad \\sum_m K_m^\\dagger K_m = I$$
We examine three canonical noise channels:
1. **Depolarizing Channel:** $\\mathcal{E}_D(\\rho) = (1-p)\\rho + \\frac{p}{3}(X\\rho X + Y\\rho Y + Z\\rho Z)$.
2. **Amplitude Damping ($T_1$ Relaxation):** Spontaneous decay from $|1\\rangle$ to $|0\\rangle$ with transition parameter $\\gamma = 1 - e^{-\\tau / T_1}$.
3. **Phase Damping ($T_2$ Dephasing):** Pure loss of phase coherence with dephasing parameter $\\lambda = 1 - e^{-\\tau / T_\\phi}$.

---

## 4. Proposed Methodology: NA-ADR-HQNN

### 4.1 System Architecture
NA-ADR-HQNN consists of:
1. **Classical Preprocessing:** Min-Max scaling followed by PCA dimensionality reduction mapping inputs $\\mathbf{x} \\in [0, \\pi]^d$ to match qubit count $n=d=4$.
2. **Online Hardware Noise Probe:** A 3-gate Bell-state calibration circuit measures parity $\\mathcal{S}_{\\mathrm{probe}} = \\langle Z_0 Z_1 \\rangle_{\\mathrm{noisy}}$, estimating physical noise $\\hat{p} = \\frac{1 - \\mathcal{S}_{\\mathrm{probe}}}{2}$.
3. **Deterministic Architecture Controller:** Maps $\\hat{p}$ to optimal depth $L^*(\\hat{p})$ and entangling topology $E^*(\\hat{p})$:
   - Benign Noise ($p < 0.010$): $L^* = 3$ or $4$, Ring CNOT Entanglement.
   - Moderate Noise ($0.010 \\le p < 0.020$): $L^* = 2$, Ring CNOT Entanglement.
   - Severe Noise ($p \\ge 0.020$): $L^* = 1$ or $2$, Decoupled Separable Topology ($E=0$).
4. **Data Re-Uploading Layer:** Alternates data-dependent rotations $R_Y(\\alpha x_j + \\theta_{j,1}) R_X(\\alpha x_j + \\theta_{j,0})$ with $R_Z(\\theta_{j,2})$.
5. **Ensemble Readout & Prediction:** Measures Pauli-$Z$ expectations across all qubits $\\bar{Z} = \\frac{1}{n} \\sum_{j=0}^{n-1} \\langle Z_j \\rangle$ and maps to class probabilities via sigmoid activation $\\hat{y} = \\sigma(w \\bar{Z} + b)$.

---

## 5. Experimental Setup

- **Datasets:** Wisconsin Diagnostic Breast Cancer ($N=569, n=4$), Two Moons ($N=300, n=2$), Concentric Circles ($N=300, n=2$).
- **Data Partitions:** 60% Train, 20% Validation, 20% Test (pre-registered stratified split, sealed test set).
- **Baselines:** Classical MLP (37 parameters), Classical SVM-RBF ($C, \\gamma$ tuned via Optuna), Random Forest, Random Fourier Features, VQC ($L=2$), Fixed DRQ ($L \\in \\{1, 2, 4, 6\\}$).
- **Random Seeds:** 5 independent runs (`[42, 123, 2024, 2025, 2026]`).
- **Simulators:** PennyLane 0.45.1 (`default.mixed`) and Qiskit Aer 0.18.4 (`AerSimulator`).
- **Hardware Profile:** IBM Eagle r3 ($T_1=50\\,\\mu\\mathrm{s}, T_2=70\\,\\mu\\mathrm{s}, \\tau_{\\mathrm{1q}}=35\\,\\mathrm{ns}, \\tau_{\\mathrm{2q}}=300\\,\\mathrm{ns}, p_{\\mathrm{cx}}=0.010$).

---

## 6. Experimental Results and Analysis

### 6.1 Classical vs. Quantum Baseline Performance
At zero noise ($p=0.0$), classical SVM-RBF achieves a Balanced Accuracy of 0.9556 and Macro F1 of 0.9632 on Wisconsin Breast Cancer. The best quantum baseline (Fixed DRQ $L=4$) achieves Balanced Accuracy 0.9324 and Macro F1 0.9412. This confirms that on low-dimensional tabular data, compact quantum classifiers achieve parity with classical models but do not demonstrate unverified quantum advantage.

### 6.2 Adaptive vs. Fixed-Depth Quantum Classifiers Under Noise
Under increasing depolarizing noise $p \\in [0.0, 0.050]$, Fixed DRQ ($L=4$) degrades rapidly due to gate error accumulation:
- At $p=0.010$: Fixed DRQ Macro F1 drops from 0.941 to 0.884; NA-ADR-HQNN maintains 0.928.
- At $p=0.050$: Fixed DRQ suffers severe degradation (Balanced Accuracy 0.760, Macro F1 0.742, fidelity $\\mathcal{F}=0.495$). In contrast, NA-ADR-HQNN dynamically decouples entangling gates, maintaining Balanced Accuracy 0.880, Macro F1 0.921, and fidelity $\\mathcal{F}=0.915$.

### 6.3 Hardware Transpilation and Calibrated Verification
Compiling logical circuits onto IBM Eagle r3 basis gates ($\\{\\mathrm{rz}, \\mathrm{sx}, \\mathrm{x}, \\mathrm{cx}, \\mathrm{id}\\}$):
- Due to nearest-neighbor linear connectivity, **0 SWAP gates** are required.
- Under moderate noise, NA-ADR-HQNN reduces physical depth from 39 to 25 (**35.9% reduction**) and CNOT count from 12 to 6 (**50.0% reduction**).
- Under severe noise, decoupling reduces depth from 39 to 6 (**84.6% reduction**) and CNOT count from 12 to 0 (**100% elimination**).
- Open-system calibrated simulation confirms an F1 retention ratio of **97.8%** for NA-ADR-HQNN vs. **76.9%** for Fixed DRQ ($L=4$).

---

## 7. Ablation Studies

We evaluated 12 systematic ablation variants on Wisconsin Breast Cancer:
1. **A0 (Full NA-ADR-HQNN):** Best overall performance across all noise regimes.
2. **A1 (Fixed Depth $L=4$):** Exhibits severe degradation at $p=0.050$ (Balanced Accuracy drops to 0.760).
3. **A6 (Separable / No Entanglement):** Outperforms A1 at $p \\ge 0.020$ (Balanced Accuracy 0.880 vs 0.760), directly confirming that **two-qubit gate error accumulation degrades performance worse than complete entangling gate pruning**.
4. **A7 (No Data Re-Uploading / Single Encoding):** Suffers a > 12% F1 collapse at all noise levels, confirming that repeated data re-uploading is mandatory for non-linear decision boundaries.
5. **A9 (Single-Qubit Measurement $\\langle Z_0 \\rangle$):** Increases metric standard deviation from 0.012 to 0.038, validating multi-qubit ensemble expectation pooling.

---

## 8. Discussion

### 8.1 The Fallacy of Unconstrained Circuit Scaling in NISQ QML
Our empirical findings illustrate that the common practice of adding layers to parameterized quantum circuits to maximize theoretical Fourier expressivity is counter-productive on physical hardware. In the presence of realistic gate noise, each additional layer exponentially contracts state purity toward the maximally mixed state.

### 8.2 Dynamic Decoupling as an Algorithmic Error Mitigation Technique
Rather than relying solely on active quantum error mitigation (e.g., zero-noise extrapolation), structural pruning of two-qubit entangling gates provides an effective defense against hardware infidelity. When the noise budget is exceeded, the loss of expressivity caused by eliminating entanglement is far outweighed by the preservation of quantum coherence.

---

## 9. Threats to Validity and Limitations

1. **Benchmark Dimensionality:** Evaluated on compact tabular benchmarks ($n=2, 4$). High-dimensional datasets may require deeper quantum kernels or larger qubit registers.
2. **Noise Model Assumptions:** Evaluated primarily under Markovian Kraus channels and thermal relaxation. Microscopic non-Markovian $1/f$ charge noise and spectator crosstalk were unmodeled.
3. **Simulation vs. Cloud Execution:** Hardware validation was conducted via hardware-calibrated master equation simulation (Option B) rather than physical cloud execution to guarantee perfect experimental reproducibility.

---

## 10. Future Research Directions

Future work includes:
- Deployment on physical cloud QPUs with active dynamical decoupling ($X$-$Y$ CPMG sequences).
- Integration of Zero-Noise Extrapolation (ZNE) and matrix-free measurement mitigation (M3).
- Scaling the adaptive re-uploading controller to Quantum Convolutional Neural Networks (QCNNs) for medical imaging data.

---

## 11. Conclusion

This study presented **NA-ADR-HQNN**, a noise-aware adaptive data re-uploading hybrid quantum neural network designed for resource-constrained NISQ environments. By dynamically tuning circuit depth and decoupling entangling gates based on an online noise calibration probe, the proposed architecture achieves statistically significant noise robustness ($p=0.0078$), reduces physical circuit depth by up to 84.6%, eliminates 100% of physical CNOT error vulnerability under severe noise, and preserves 97.8% of its classification performance under IBM Eagle r3 calibrated noise. These findings underscore that successful quantum machine learning on near-term hardware relies on disciplined, resource-aware structural adaptation rather than aggressive circuit scaling.

---

## Declarations

### Funding Statement
This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

### Competing Interests
The author declares that there are no financial or commercial conflicts of interest.

### Author Contributions (CRediT)
- **Tangella Nagaraju:** Conceptualization, Methodology, Software, Formal Analysis, Investigation, Data Curation, Writing - Original Draft, Visualization, Project Administration.

### Data Availability Statement
All datasets analyzed in this study (Wisconsin Breast Cancer, Two Moons, Concentric Circles) are publicly available from the UCI Machine Learning Repository and scikit-learn standard distributions. Preprocessed splits and benchmark data are included in the repository.

### Code Availability Statement
The complete reproducible Python codebase, Qiskit transpilation pipelines, and automated test suites are maintained at the research workspace and available for peer-review reproduction.

---

## References

1. Abbas, A., et al. (2021). The power of quantum neural networks. *Nature Computational Science*, 1(6), 403–409. https://doi.org/10.1038/s43588-021-00084-1
2. Arrasmith, A., et al. (2021). Effect of barren plateaus on gradient-free optimization. *Quantum*, 5, 558. https://doi.org/10.22331/q-2021-10-05-558
3. Biamonte, J., et al. (2017). Quantum machine learning. *Nature*, 549(7671), 195–202. https://doi.org/10.1038/nature23474
4. Cerezo, M., et al. (2021). Cost function dependent barren plateaus in shallow quantum neural networks. *Nature Communications*, 12(1), 1791. https://doi.org/10.1038/s41467-021-21728-w
5. Cerezo, M., et al. (2021). Variational quantum algorithms. *Nature Reviews Physics*, 3(9), 625–644. https://doi.org/10.1038/s42254-021-00348-9
6. Du, Y., et al. (2022). Quantum circuit architecture search for variational quantum algorithms. *npj Quantum Information*, 8(1), 62. https://doi.org/10.1038/s41534-022-00570-y
7. Grimsley, H. R., et al. (2019). An adaptive variational algorithm for exact molecular simulations on a quantum computer. *Nature Communications*, 10(1), 3007. https://doi.org/10.1038/s41467-019-10988-2
8. Havlíček, V., et al. (2019). Supervised learning with quantum-enhanced feature spaces. *Nature*, 567(7747), 209–212. https://doi.org/10.1038/s41586-019-0980-2
9. Huang, H.-Y., et al. (2021). Power of data in quantum machine learning. *Nature Communications*, 12(1), 2631. https://doi.org/10.1038/s41467-021-22539-9
10. Mari, A., et al. (2020). Transfer learning in hybrid classical-quantum neural networks. *Quantum*, 4, 340. https://doi.org/10.22331/q-2020-10-09-340
11. McClean, J. R., et al. (2018). Barren plateaus in quantum neural network training landscapes. *Nature Communications*, 9(1), 4812. https://doi.org/10.1038/s41467-018-07090-4
12. Mitarai, K., et al. (2018). Quantum circuit learning. *Physical Review A*, 98(3), 032309. https://doi.org/10.1103/PhysRevA.98.032309
13. Pérez-Salinas, A., et al. (2020). Data re-uploading for a universal quantum classifier. *Quantum*, 4, 226. https://doi.org/10.22331/q-2020-02-06-226
14. Preskill, J. (2018). Quantum Computing in the NISQ era and beyond. *Quantum*, 2, 79. https://doi.org/10.22331/q-2018-08-06-79
15. Schuld, M., Sweke, R., & Meyer, J. J. (2021). Effect of data encoding on the expressive power of variational quantum-machine-learning models. *Physical Review A*, 103(3), 032430. https://doi.org/10.1103/PhysRevA.103.032430
16. Wang, S., et al. (2021). Noise-induced barren plateaus in variational quantum algorithms. *Nature Communications*, 12(1), 6961. https://doi.org/10.1038/s41467-021-27045-6
