# Mathematical Formulation of Quantum Noise Models in NA-ADR-HQNN

**Author:** Tangella Nagaraju  
**Research Project:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Domain:** Quantum Machine Learning / NISQ Quantum Computing  

---

## 1. Density Matrix Formalism & Open Quantum Systems

On Noisy Intermediate-Scale Quantum (NISQ) devices, environmental interactions cause quantum systems to evolve non-unitarily. A state is represented by a density operator $\rho \in \mathcal{S}(\mathcal{H})$, satisfying:
1. **Hermiticity:** $\rho = \rho^\dagger$
2. **Unit Trace:** $\mathrm{Tr}(\rho) = 1$
3. **Positive Semidefiniteness:** $\rho \ge 0 \iff \langle \psi | \rho | \psi \rangle \ge 0 \quad \forall |\psi\rangle \in \mathcal{H}$

Under physical Markovian noise, the temporal evolution of $\rho$ is governed by a completely positive trace-preserving (CPTP) quantum map $\mathcal{E}: \mathcal{S}(\mathcal{H}) \to \mathcal{S}(\mathcal{H})$.

---

## 2. Kraus Representation Theorem

By the Stinespring and Kraus dilation theorems, any CPTP map $\mathcal{E}$ acting on a Hilbert space of dimension $d$ can be expressed in operator-sum form:
$$\mathcal{E}(\rho) = \sum_{k=0}^{K-1} K_k \rho K_k^\dagger$$
where $\{K_k\}_{k=0}^{K-1}$ are Kraus operators satisfying the trace-preservation completeness relation:
$$\sum_{k=0}^{K-1} K_k^\dagger K_k = \mathbb{I}_d$$

---

## 3. Physical Noise Channel Catalog

### 3.1 Depolarizing Channel (Symmetric Pauli Noise)
The depolarizing channel models uniform loss of quantum coherence across the Bloch sphere:
$$\mathcal{E}_{\mathrm{dep}}(\rho) = (1 - p)\rho + \frac{p}{3}\left(X\rho X + Y\rho Y + Z\rho Z\right)$$
Kraus operators:
$$K_0 = \sqrt{1 - p}\,\mathbb{I}, \quad K_1 = \sqrt{\frac{p}{3}}\,X, \quad K_2 = \sqrt{\frac{p}{3}}\,Y, \quad K_3 = \sqrt{\frac{p}{3}}\,Z$$

### 3.2 Amplitude Damping Channel (Energy Relaxation $T_1$)
Models irreversible energy loss to the environment (e.g., spontaneous photon emission in transmon qubits):
$$K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1 - p} \end{pmatrix}, \quad K_1 = \begin{pmatrix} 0 & \sqrt{p} \\ 0 & 0 \end{pmatrix}$$
where $p = 1 - e^{-\tau / T_1}$. The excited state population decays exponentially: $\rho_{11}(t) = \rho_{11}(0) e^{-t/T_1}$.

### 3.3 Phase Damping Channel (Pure Dephasing $T_2^*$)
Models loss of phase coherence without energy exchange with the environment:
$$K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1 - p} \end{pmatrix}, \quad K_1 = \begin{pmatrix} 0 & 0 \\ 0 & \sqrt{p} \end{pmatrix}$$
where $p = 1 - e^{-\tau / T_\phi}$. Off-diagonal coherence terms decay as $\rho_{01}(t) = \rho_{01}(0) e^{-t/T_2}$.

### 3.4 Bit-Flip and Phase-Flip Channels
- **Bit-Flip:** $K_0 = \sqrt{1-p}\,\mathbb{I}, \quad K_1 = \sqrt{p}\,X$
- **Phase-Flip:** $K_0 = \sqrt{1-p}\,\mathbb{I}, \quad K_1 = \sqrt{p}\,Z$

### 3.5 Classical SPAM (State Preparation and Measurement) Readout Errors
Measurement outcomes are perturbed according to a stochastic confusion matrix $\mathbf{M} \in \mathbb{R}^{2 \times 2}$:
$$\mathbf{M} = \begin{pmatrix} 1 - p_{01} & p_{10} \\ p_{01} & 1 - p_{10} \end{pmatrix}$$
where $p_{01} = \mathbb{P}(\text{read } 1 \mid \text{state } |0\rangle)$ and $p_{10} = \mathbb{P}(\text{read } 0 \mid \text{state } |1\rangle)$.
For ensemble expectation values of $Z$:
$$\langle Z \rangle_{\mathrm{noisy}} = (1 - p_{01} - p_{10})\langle Z \rangle_{\mathrm{ideal}} + (p_{10} - p_{01})$$

### 3.6 Combined Multi-Mechanism Noise Model
Composes depolarizing, amplitude damping, and phase damping sequentially after each parametric gate:
$$\mathcal{E}_{\mathrm{comb}} = \mathcal{E}_{\mathrm{phase}} \circ \mathcal{E}_{\mathrm{amp}} \circ \mathcal{E}_{\mathrm{dep}}$$
resulting in a 16-operator product Kraus representation.

### 3.7 IBM Transmon Thermal Relaxation
Calibrated to physical superconducting transmon metrics:
- $T_1 = 50\,\mu\mathrm{s}$
- $T_2 = 70\,\mu\mathrm{s}$ (bounded by $T_2 \le 2T_1$)
- Single-qubit pulse duration $\tau_g^{(1)} = 50\,\mathrm{ns}$
- Two-qubit CNOT pulse duration $\tau_g^{(2)} = 300\,\mathrm{ns}$
- Dephasing time $T_\phi = \left( \frac{1}{T_2} - \frac{1}{2T_1} \right)^{-1} = 233.3\,\mu\mathrm{s}$.
