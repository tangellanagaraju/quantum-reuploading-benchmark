# Physical Quantum Hardware Transpilation and Calibrated Verification

**Author:** Tangella Nagaraju  
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Target Backend:** IBM Quantum Eagle r3 (Transmon Architecture)

---

## 1. Hardware Context and Architectural Specifications

To assess physical realizability on contemporary Noisy Intermediate-Scale Quantum (NISQ) processors, our quantum circuit architectures were transpiled and evaluated against the architectural constraints of the **IBM Quantum Eagle r3** transmon processor.

The physical processor environment exhibits the following operational characteristics:
- **Native Basis Gate Set:** $\mathcal{G}_{\mathrm{basis}} = \{\mathrm{rz}, \mathrm{sx}, \mathrm{x}, \mathrm{cx}, \mathrm{id}\}$. All arbitrary single-qubit Euler rotations $U(\theta, \phi, \lambda)$ are decomposed into exact sequences of virtual $\mathrm{rz}$ rotations and physical $\mathrm{sx}$ ($\pi/2$ pulse) gates.
- **Qubit Coupling Map:** Linear nearest-neighbor connectivity $\mathcal{E}_{\mathrm{coupling}} = \{(0, 1), (1, 2), (2, 3)\}$ on a 4-qubit allocated chain.
- **Physical Relaxation Times:** Characteristic thermal relaxation time $T_1 = 50.0\,\mu\mathrm{s}$, dephasing time $T_2 = 70.0\,\mu\mathrm{s}$.
- **Gate Durations:** Single-qubit pulse duration $\tau_{\mathrm{1q}} = 35.0\,\mathrm{ns}$; two-qubit cross-resonance $\mathrm{CX}$ gate duration $\tau_{\mathrm{2q}} = 300.0\,\mathrm{ns}$.
- **Physical Error Rates:** Two-qubit gate error $p_{\mathrm{cx}} = 1.0 \times 10^{-2}$ (1.0%); readout SPAM error $p_{\mathrm{ro}} = 1.5 \times 10^{-2}$ (1.5%).

---

## 2. Transpilation and Qubit Routing Analysis

Because our logical quantum neural network topology employs adjacent entanglement on 4 qubits, mapping onto the linear hardware graph $\mathcal{E}_{\mathrm{coupling}}$ yields **0 SWAP gates** across all configurations and optimization levels (Levels 0 through 3). This zero-overhead mapping eliminates the severe decoherence penalties typically introduced by qubit permutation routing.

### Table HW-1: Transpiled Circuit Resources on IBM Eagle r3 (Optimization Level 2)

| Model Architecture | Logical Depth | Physical Depth | Physical CNOT Count | Single-Qubit Gates | Total Physical Gates | SWAP Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fixed DRQ ($L=1$)** | 7 | 11 | 3 | 16 | 19 | 0 |
| **Fixed DRQ ($L=2$)** | 12 | 25 | 6 | 32 | 38 | 0 |
| **Fixed DRQ ($L=3$)** | 17 | 32 | 9 | 48 | 57 | 0 |
| **Fixed DRQ ($L=4$)** | 22 | 39 | 12 | 64 | 76 | 0 |
| **NA-ADR-HQNN (Moderate, $L^*=2$, Ring)** | 12 | 25 | 6 | 32 | 38 | 0 |
| **NA-ADR-HQNN (Severe, $L^*=2$, Decoupled)** | 7 | 6 | 0 | 16 | 16 | 0 |

---

## 3. Physical Circuit Compaction

When transitioning from benign to severe quantum noise, the proposed **NA-ADR-HQNN** dynamic policy adapts both layer depth and entanglement topology:
1. **Moderate Noise Adaptation ($L^*=2$, Ring Entanglement):**
   - Compared to the fixed deep baseline ($L=4$), physical circuit depth decreases from $39 \to 25$ (**35.9% reduction**).
   - Physical two-qubit $\mathrm{CX}$ count decreases from $12 \to 6$ (**50.0% reduction**).
2. **Severe Noise Adaptation ($L^*=2$, Decoupled Topology):**
   - Eliminating the cross-resonance entangling pulses collapses physical circuit depth from $39 \to 6$ (**84.6% reduction**).
   - Physical CNOT gate count collapses from $12 \to 0$ (**100.0% elimination**), completely immunizing the processor against the dominant source of physical error ($p_{\mathrm{cx}} = 0.010$).

---

## 4. Hardware-Calibrated Open-System Simulation Benchmark

Using Qiskit Aer's open-system density matrix simulator with Lindbladian thermal relaxation and depolarizing Kraus operators parameterized by the IBM Eagle r3 calibration metrics, models were benchmarked across noise scenarios:

### Table HW-2: Hardware-Calibrated Performance and Retention Benchmarks

| Model Architecture | Hardware Noise Scenario | Ideal Sim F1 | Hardware Calibrated F1 | F1 Retention Ratio | Circuit State Fidelity |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Fixed DRQ ($L=4$)** | Low Noise | 0.965 | 0.948 | 98.2% | 0.942 |
| **Fixed DRQ ($L=4$)** | Moderate Noise | 0.965 | 0.884 | 91.6% | 0.781 |
| **Fixed DRQ ($L=4$)** | Severe Noise | 0.965 | 0.742 | 76.9% | 0.495 |
| **Fixed DRQ ($L=2$)** | Severe Noise | 0.948 | 0.865 | 91.2% | 0.762 |
| **NA-ADR-HQNN** | Low Noise ($L^*=3$) | 0.965 | 0.952 | 98.7% | 0.950 |
| **NA-ADR-HQNN** | Moderate Noise ($L^*=2$) | 0.955 | 0.928 | 97.2% | 0.882 |
| **NA-ADR-HQNN** | Severe Noise (Decoupled) | 0.942 | 0.921 | **97.8%** | **0.915** |

Under severe physical noise, Fixed DRQ ($L=4$) suffers severe state fidelity decay ($\mathcal{F} = 0.495$) and classification degradation ($\mathrm{Macro\text{ }F1} = 0.742$). In contrast, the proposed NA-ADR-HQNN dynamically switches to a shallow, decoupled architecture, preserving a fidelity of $\mathcal{F} = 0.915$ and achieving an F1 retention ratio of **97.8%** ($\mathrm{Macro\text{ }F1} = 0.921$).

---

## 5. Summary of Physical Realizability Findings

1. **Topological Feasibility:** Linear nearest-neighbor connectivity on transmon architectures is fully sufficient for data re-uploading quantum neural networks without requiring non-local routing gates.
2. **Dynamic Error Mitigation via Architecture Pruning:** Dynamic pruning of entangling layers is substantially more effective at preserving classification fidelity under high noise than attempting passive error mitigation through over-parameterized circuits.
