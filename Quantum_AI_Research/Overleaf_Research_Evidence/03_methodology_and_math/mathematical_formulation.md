# Mathematical Formulation of NA-ADR-HQNN
## Noise-Aware Adaptive Data Re-Uploading Hybrid Quantum Neural Network

**Author:** Tangella Nagaraju  
**Affiliation:** Department of Computer Science and Engineering (AI & ML)  
**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*

---

### 1. Classical Input Representation and Dimensional Transformation

Let $\vec{x}_{\text{raw}} \in \mathbb{R}^D$ denote a raw classical sample vector. The input is first mapped to bounded phase angles via deterministic min-max affine rescaling:
$$\vec{x} = \phi(\vec{x}_{\text{raw}}) \in [0, \pi]^d, \quad x_j = \pi \cdot \frac{x_{\text{raw}, j} - \min(X_{*, j})}{\max(X_{*, j}) - \min(X_{*, j}) + \epsilon}$$
where $d \le n_q$ corresponds to the active qubit register dimension. If raw dimensionality $D > n_q$, an orthogonal linear projection (e.g., principal component analysis fitted exclusively on training data) contracts $D \to d$ without information leakage.

---

### 2. Initial Quantum State and Encoding Operator

The quantum register of $n$ qubits is initialized in the computational ground state:
$$|0\rangle^{\otimes n} = \bigotimes_{i=1}^n |0\rangle_i, \quad \rho_0 = |0\rangle^{\otimes n} \langle 0|^{\otimes n}$$

In standard single-encoding circuits, data is loaded once. In our proposed **Data Re-Uploading** formulation, classical features $\vec{x}$ are repeatedly uploaded across every layer $l \in \{1, \dots, L\}$. For each qubit $i \in \{1, \dots, n\}$ in layer $l$, the data-encoding and parameterized rotation operator $S_{l, i}(x_i, \vec{\theta}_{l, i})$ is defined as:
$$S_{l, i}(x_i, \vec{\theta}_{l, i}) = R_z(\theta_{l, i, 2}) \cdot R_y\left(\alpha(p) x_i + \theta_{l, i, 1}\right) \cdot R_x\left(\alpha(p) x_i + \theta_{l, i, 0}\right)$$
where:
- $\vec{\theta}_{l, i} = (\theta_{l, i, 0}, \theta_{l, i, 1}, \theta_{l, i, 2}) \in [-\pi, \pi]^3$ are trainable variational parameters.
- $R_k(\phi) = \exp\left(-i \frac{\phi}{2} \sigma_k\right)$ denotes the standard single-qubit Pauli rotation generator for $k \in \{x, y, z\}$.
- $\alpha(p) \in (0, 1]$ represents the **Noise-Adaptive Angle Contraction Factor**, defined as:
  $$\alpha(p) = \max\left(\alpha_{\text{min}},\, 1 - \kappa p\right)$$
  with slope coefficient $\kappa = 0.5$ and minimum bound $\alpha_{\text{min}} = 0.10$. Under high environmental error rates $p$, contracting the rotation angle suppresses runaway phase drift and gate over-rotation caused by noise.

---

### 3. Entangling Topologies and Decoupling Superoperator

Following the single-qubit rotations, an entangling block $W_l$ is applied to generate multi-qubit correlations:
$$W_l(\text{topology}) = \begin{cases}
\mathbb{I}^{\otimes n}, & \text{if topology} = \text{"none"} \quad (\text{separable}) \\
\prod_{i=1}^{n-1} \text{CNOT}_{i, i+1}, & \text{if topology} = \text{"linear"} \\
\left(\prod_{i=1}^{n-1} \text{CNOT}_{i, i+1}\right) \cdot \text{CNOT}_{n, 1}, & \text{if topology} = \text{"circular"}
\end{cases}$$

**Noise-Aware Entanglement Pruning Rule:**  
Two-qubit CNOT gates exhibit physical gate error rates $p_{\text{2Q}} \approx 10 \cdot p_{\text{1Q}}$ on superconducting transmon architectures. To prevent multi-qubit error cascades:
$$\text{topology}(p) = \begin{cases}
\text{"linear"}, & \text{if } p \le p_{\text{crit}} = 0.020 \\
\text{"none"}, & \text{if } p > p_{\text{crit}} \quad (\text{active CNOT pruning})
\end{cases}$$

---

### 4. Full Unitary Layer and Fourier Frequency Expansion

A single data re-uploading block $U_l(\vec{x}, \vec{\theta}_l)$ is given by:
$$U_l(\vec{x}, \vec{\theta}_l) = W_l \cdot \left(\bigotimes_{i=1}^n S_{l, i}(x_i, \vec{\theta}_{l, i})\right)$$

The complete ideal unitary evolution across $L$ layers is:
$$U(\vec{x}, \vec{\theta}) = \prod_{l=1}^L U_l(\vec{x}, \vec{\theta}_l) = U_L(\vec{x}, \vec{\theta}_L) U_{L-1}(\vec{x}, \vec{\theta}_{L-1}) \cdots U_1(\vec{x}, \vec{\theta}_1)$$

**Theorem (Fourier Frequency Expressibility):**  
Following the harmonic decomposition of parameterized quantum circuits (Schuld et al., 2021; Pérez-Salinas et al., 2020), any expectation value of an observable $\hat{\mathcal{M}}$ measured on the state $|\psi(\vec{x}, \vec{\theta})\rangle = U(\vec{x}, \vec{\theta}) |0\rangle^{\otimes n}$ expresses as a multi-dimensional truncated Fourier series:
$$f(\vec{x}; \vec{\theta}) = \langle \psi(\vec{x}, \vec{\theta}) | \hat{\mathcal{M}} | \psi(\vec{x}, \vec{\theta}) \rangle = \sum_{\vec{\omega} \in \Omega_L} c_{\vec{\omega}}(\vec{\theta}) e^{i \vec{\omega} \cdot \vec{x}}$$
where the accessible frequency spectrum is bounded by layer depth $L$:
$$\Omega_L = \left\{ \vec{\omega} = (\omega_1, \dots, \omega_d) \in \mathbb{Z}^d \;:\; |\omega_j| \le L \right\}$$
Hence, scaling depth $L$ linearly expands the spectral frequency bandwidth quadratically, enabling the model to fit high-frequency classification boundaries.

---

### 5. Quantum Noise Evolution and Density Matrix Representation

In realistic NISQ execution, state evolution is non-unitary and governed by a completely positive trace-preserving (CPTP) superoperator $\mathcal{E}_p$. The open-system dynamics are modeled via Kraus operators $\{K_k\}_{k=1}^M$:
$$\rho \mapsto \mathcal{E}_p(\rho) = \sum_{k=1}^M K_k \rho K_k^\dagger, \quad \sum_{k=1}^M K_k^\dagger K_k = \mathbb{I}$$

The full mixed-state evolution across $L$ noisy layers is:
$$\rho_L(\vec{x}, \vec{\theta}, p) = \left( \mathcal{E}_p \circ \mathcal{U}_L \circ \mathcal{E}_p \circ \mathcal{U}_{L-1} \circ \cdots \circ \mathcal{E}_p \circ \mathcal{U}_1 \right)(\rho_0)$$
where $\mathcal{U}_l(\rho) = U_l \rho U_l^\dagger$.

#### Evaluated Noise Superoperators:
1. **Single-Qubit Depolarizing Channel:**
   $$\mathcal{E}_{\text{depol}}(\rho) = (1 - p)\rho + \frac{p}{3}\left(X\rho X + Y\rho Y + Z\rho Z\right)$$
2. **Generalized Amplitude Damping Channel ($T_1$ relaxation):**
   $$K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1 - p} \end{pmatrix}, \quad K_1 = \begin{pmatrix} 0 & \sqrt{p} \\ 0 & 0 \end{pmatrix}$$
3. **Phase Damping Channel ($T_2$ pure dephasing):**
   $$K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1 - p} \end{pmatrix}, \quad K_1 = \begin{pmatrix} 0 & 0 \\ 0 & \sqrt{p} \end{pmatrix}$$

---

### 6. Ensemble Observable Measurement and Classification Layer

To enhance signal-to-noise ratio under symmetric depolarizing decay, we define the **Multi-Qubit Ensemble Pauli-Z Observable**:
$$\hat{\mathcal{M}}_{\text{ens}} = \sum_{i=1}^n w_i Z_i, \quad \vec{w} \in \mathbb{R}^n, \quad \sum_{i=1}^n w_i = 1$$
where $Z_i = \mathbb{I}^{\otimes (i-1)} \otimes Z \otimes \mathbb{I}^{\otimes (n-i)}$.

The expected ensemble measurement is:
$$\langle \hat{\mathcal{M}}_{\text{ens}} \rangle = \text{Tr}\left[ \hat{\mathcal{M}}_{\text{ens}} \cdot \rho_L(\vec{x}, \vec{\theta}, p) \right] = \sum_{i=1}^n w_i \langle Z_i \rangle \in [-1, 1]$$

The classical classification prediction $\hat{y} \in [0, 1]$ is generated via an affine sigmoid output neuron:
$$\hat{y}(\vec{x}) = \sigma\left( \beta \langle \hat{\mathcal{M}}_{\text{ens}} \rangle + b \right) = \frac{1}{1 + \exp\left(-(\beta \langle \hat{\mathcal{M}}_{\text{ens}} \rangle + b)\right)}$$
with trainable scale $\beta \in \mathbb{R}$ and bias $b \in \mathbb{R}$.

---

### 7. Multi-Objective Resource-Constrained Objective Function

To resolve the trade-off between classification accuracy, quantum circuit depth, two-qubit gate overhead, and noise resilience, the controller optimizes a unified scalar objective:
$$J(\vec{\theta}, a; p) = \mathcal{L}_{\text{cls}}(\vec{\theta}, a) + \lambda_g G_{\text{norm}}(a) + \lambda_d D_{\text{norm}}(a) + \lambda_r \mathcal{L}_{\text{robust}}(a, p)$$

Where:
1. **Binary Cross-Entropy Classification Loss:**
   $$\mathcal{L}_{\text{cls}}(\vec{\theta}, a) = -\frac{1}{N_{\text{val}}} \sum_{j=1}^{N_{\text{val}}} \left[ y_j \log \hat{y}_j + (1 - y_j) \log(1 - \hat{y}_j) \right]$$
2. **Normalized Two-Qubit Gate Overhead:**
   $$G_{\text{norm}}(a) = \frac{G_{\text{2Q}}(a)}{G_{\text{max}}}, \quad G_{\text{max}} = 18.0$$
3. **Normalized Circuit Depth Overhead:**
   $$D_{\text{norm}}(a) = \frac{D(a)}{D_{\text{max}}}, \quad D_{\text{max}} = 30.0$$
4. **Noise Robustness Loss:**
   $$\mathcal{L}_{\text{robust}}(a, p) = \frac{|\mathcal{L}_{\text{val}}(a; p) - \mathcal{L}_{\text{val}}(a; 0)|}{\mathcal{L}_{\text{val}}(a; 0) + \epsilon}$$
   which explicitly penalizes architectures whose out-of-sample loss explodes under environmental noise relative to ideal simulation.
5. **Penalty Hyperparameters:**
   $\lambda_g = 0.15$, $\lambda_d = 0.10$, $\lambda_r = 0.20$ pre-registered in `configs/resource_constraints.yaml`.

---

### 8. Discrete Architecture Controller Decision Rules

The discrete architecture $a = (L, \text{topology}, \alpha)$ cannot be differentiated via continuous backpropagation. Instead, the **Noise-Aware Adaptive Controller** $\mathcal{C}$ executes a closed-loop two-stage decision mapping:

$$\mathcal{C}: (p_{\text{eff}}, \mathcal{B}_{\text{hard}}) \mapsto a^* \in \mathcal{A}_{\text{feasible}}$$

1. **Hard Feasibility Filter:**
   $$\mathcal{A}_{\text{feasible}} = \left\{ a \in \mathcal{A} \;:\; D(a) \le D_{\text{max}} \;\land\; G_{\text{2Q}}(a) \le G_{\text{max}} \;\land\; P(a) \le P_{\text{max}} \right\}$$
2. **Discrete Noise-to-Depth Mapping Table:**
   $$L(p_{\text{eff}}) = \begin{cases}
   4, & \text{if } p_{\text{eff}} \le 0.002 \quad (\text{maximal expressibility}) \\
   3, & \text{if } 0.002 < p_{\text{eff}} \le 0.008 \\
   2, & \text{if } 0.008 < p_{\text{eff}} \le 0.020 \\
   1, & \text{if } p_{\text{eff}} > 0.020 \quad (\text{shallow noise resilience})
   \end{cases}$$
3. **Optimal Selection Operator with Lexicographic Tie-Breaking:**
   $$a^* = \arg\min_{a \in \mathcal{A}_{\text{feasible}}} J(\vec{\theta}^*, a; p_{\text{eff}})$$
   Ties broken deterministically: $\min \mathcal{L}_{\text{cls}} \to \min G_{\text{2Q}} \to \min D \to \text{lexicographic architecture ID}$.
