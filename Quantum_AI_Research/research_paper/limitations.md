# Scientific Limitations & Methodological Constraints

**Author:** Tangella Nagaraju  
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Phase:** Phase 8 Assessment  

---

## 1. Classical Simulation Constraints vs. Physical Quantum Hardware

While the Kraus operator formalism on PennyLane's `default.mixed` density matrix simulator provides exact, deterministic mathematical solutions for Markovian open quantum systems:
1. **Simulation Exponential Scaling:** Exact density matrix simulation scales as $\mathcal{O}(4^n)$, restricting full density matrix parameter-shift differentiation to $n \le 8$ qubits on classical workstations without distributed HPC memory.
2. **Non-Markovian Environmental Effects:** Physical superconducting transmon processors (such as IBM Quantum systems) exhibit non-Markovian noise components, including low-frequency $1/f$ flux noise, two-level system (TLS) defect dynamics, and drift in qubit microwave drive frequencies between calibration cycles that are not fully captured by static Kraus maps.
3. **Crosstalk & Correlated Multi-Qubit Errors:** The current noise channels model independent single-qubit errors and uncorrelated two-qubit depolarizing channels, while physical hardware can exhibit spatial spectator crosstalk and simultaneous multi-qubit correlated decay.

---

## 2. Dataset Scope & Feature Dimensionality

1. **Dimensionality Reduction Constraints:** Clinical benchmark datasets with high original dimensionality (e.g., Wisconsin Breast Cancer with $d=30$) were compressed to $n=4$ dimensions via Principal Component Analysis (PCA) to match near-term NISQ qubit capacities. While PCA preserves $> 85\%$ of the total sample variance, non-linear geometric correlations may be partially attenuated.
2. **Benchmark Modality:** Benchmarking was conducted on tabular and geometric classification problems. Quantum advantage claims for tabular classification are scientifically unfounded in the literature; our study investigates resource efficiency, Pareto dominance, and trainability preservation rather than generic quantum supremacy.

---

## 3. Finite Shot Sampling Trade-offs

1. **Shot Noise Stochasticity:** While exact expectation values $\langle Z \rangle$ eliminate finite-sampling variance during architecture optimization, physical execution requires discrete measurement shot sampling ($S \in \{512, 1024, 4096\}$). As shown in Task 11, sampling introduces stochastic variance of order $\mathcal{O}(1/\sqrt{S})$, which slightly perturbs threshold decision boundaries.
2. **Shot Overhead:** Evaluating gradient estimates via parameter-shift on physical hardware requires $2P$ circuit executions, compounding the measurement shot overhead.

---

## 4. Generalizability of the Adaptive Controller

1. **Noise Characterization Dependency:** The adaptive controller relies on an initial noise estimate $\hat{p}$. In Task 6, sensitivity analysis confirmed robustness to moderate estimation errors ($\pm 50\%$), but catastrophic mischaracterization ($\hat{p} \gg p$ or $\hat{p} \ll p$) may trigger suboptimal depth selection.
2. **Heuristic Tie-Breaking:** In rare degenerate cases where multi-objective scores $J$ are identical, tie-breaking deterministically selects the architecture with fewer two-qubit CNOT gates to minimize physical decoherence.
