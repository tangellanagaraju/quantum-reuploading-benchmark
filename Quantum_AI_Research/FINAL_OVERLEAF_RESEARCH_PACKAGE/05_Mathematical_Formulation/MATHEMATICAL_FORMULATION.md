# Mathematical Formulation of NA-ADR-HQNN (Verified Source-Code Alignment)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Protocol Version:** `3.1-phase13c`  
**Verified Against Source Modules:**  
- [src/datasets/dataset_loader.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/datasets/dataset_loader.py)  
- [src/adaptive_circuits/adaptive_qnn.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/adaptive_circuits/adaptive_qnn.py)  
- [src/adaptive_circuits/noise_aware_drq.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/adaptive_circuits/noise_aware_drq.py)  
- [src/optimization/resource_optimizer.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/optimization/resource_optimizer.py)  
- [src/optimization/controller.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/optimization/controller.py)

---

## 1. Input Space & Leakage-Free Feature Embedding Map

Given a raw input vector $\mathbf{x}^{\mathrm{raw}} \in \mathbb{R}^d$ from dataset $\mathcal{D}$ partitioned by stratified 60/20/20 splits ($\mathcal{D}_{\mathrm{train}}, \mathcal{D}_{\mathrm{val}}, \mathcal{D}_{\mathrm{test}}$), all preprocessing statistics are fitted exclusively on $\mathcal{D}_{\mathrm{train}}$:
1. Feature standardization: $\tilde{\mathbf{x}} = (\mathbf{x}^{\mathrm{raw}} - \boldsymbol{\mu}_{\mathrm{train}}) \oslash \boldsymbol{\sigma}_{\mathrm{train}}$.
2. Dimensionality alignment ($n_q \in \{2, 4\}$ qubits):
   - When $n_q < d$ (`breast_cancer`: $d=30 \to n_q=4$), PCA projection $\mathbf{z} = \mathbf{W}_{\mathrm{PCA}}^{\top} \tilde{\mathbf{x}} \in \mathbb{R}^{n_q}$ fitted on $\mathcal{D}_{\mathrm{train}}$.
   - When $n_q = d$ (`moons`, `circles`: $d=2 \to n_q=2$), $\mathbf{z} = \tilde{\mathbf{x}}$.
3. Angle rescaling fitted on $\mathcal{D}_{\mathrm{train}}$ to map training coordinates into $[0, \pi]$:
   $$x_i = \pi \cdot \frac{z_i - z_{i,\min}^{\mathrm{train}}}{z_{i,\max}^{\mathrm{train}} - z_{i,\min}^{\mathrm{train}} + \epsilon} \in \mathbb{R}, \qquad i \in \{0, \dots, n_q - 1\}.$$

---

## 2. Quantum State Space & Elementary Rotation Gates

The quantum register spans the $2^{n_q}$-dimensional Hilbert space $\mathcal{H} = (\mathbb{C}^2)^{\otimes n_q}$, initialized in the computational ground state $|0\rangle^{\otimes n_q}$ ($\rho_0 = |0\rangle\langle 0|^{\otimes n_q}$). Each single-qubit Pauli rotation implemented via PennyLane (`qml.RX`, `qml.RY`, `qml.RZ`) and Qiskit (`qc.rx`, `qc.ry`, `qc.rz`) acts on qubit $i$ as:
$$R_X(\phi) = \exp\!\left(-i \frac{\phi}{2} X\right) = \begin{pmatrix} \cos(\phi/2) & -i\sin(\phi/2) \\ -i\sin(\phi/2) & \cos(\phi/2) \end{pmatrix},$$
$$R_Y(\phi) = \exp\!\left(-i \frac{\phi}{2} Y\right) = \begin{pmatrix} \cos(\phi/2) & -\sin(\phi/2) \\ \sin(\phi/2) & \cos(\phi/2) \end{pmatrix},$$
$$R_Z(\phi) = \exp\!\left(-i \frac{\phi}{2} Z\right) = \begin{pmatrix} e^{-i\phi/2} & 0 \\ 0 & e^{i\phi/2} \end{pmatrix}.$$

---

## 3. Data Re-Uploading Parameterized Unitary & Entanglement Topologies

For a candidate architecture $a = (L, E)$ with $L \in \{1, 2, 4, 6\}$ re-uploading blocks and entanglement topology $E \in \{\text{none}, \text{linear}, \text{circular}\}$, trainable circuit rotation tensor $\boldsymbol{\theta} \in \mathbb{R}^{L \times n_q \times 3}$, and input scaling factor $\alpha > 0$ ($\alpha = 1.0$ in candidate clean training):

### 3.1 Single Re-Uploading Data-Encoding Block (`adaptive_qnn.py` L156–161)
In block $\ell \in \{0, \dots, L-1\}$, the single-qubit encoding-and-variational layer transforms all wires in parallel (ASAP depth = $3$):
$$U_{\mathrm{rot}}^{(\ell)}(\mathbf{x}, \boldsymbol{\theta}_{\ell}) = \bigotimes_{i=0}^{n_q - 1} R_Z\!\big(\theta_{\ell,i,2}\big)\, R_Y\!\big(\alpha x_{i \bmod d_x} + \theta_{\ell,i,1}\big)\, R_X\!\big(\alpha x_{i \bmod d_x} + \theta_{\ell,i,0}\big).$$
Notice that matrix multiplication reads right-to-left ($R_X$ applied first, then $R_Y$, then $R_Z$).

### 3.2 Entangling Layer Definitions (`adaptive_qnn.py` L163–168, `circuit_converter.py` L40–46)
With $\mathrm{CNOT}_{c,t} = |0\rangle\langle 0|_c \otimes I_t + |1\rangle\langle 1|_c \otimes X_t$:
1. **Non-Entangling ($E = \text{none}$):** $U_{\mathrm{ent}}^{(E=\text{none})} = I^{\otimes n_q}$, $G_{\mathrm{CNOT}} = 0$.
2. **Linear Nearest-Neighbor ($E = \text{linear}$, $n_q > 1$):**
   $$U_{\mathrm{ent}}^{(E=\text{linear})} = \prod_{i=0}^{n_q - 2} \mathrm{CNOT}_{i,\, i+1}, \qquad G_{\mathrm{CNOT}} = (n_q - 1)L.$$
3. **Circular / Ring ($E = \text{circular}$, $n_q > 1$):**
   $$U_{\mathrm{ent}}^{(E=\text{circular})} = \prod_{i=0}^{n_q - 1} \mathrm{CNOT}_{i,\, (i+1) \bmod n_q}, \qquad G_{\mathrm{CNOT}} = n_q L.$$

### 3.3 Full Pure-State Parameterized Circuit (`default.qubit`)
$$|\psi(\mathbf{x}; \boldsymbol{\theta})\rangle = \left[ \prod_{\ell=L-1}^{0} U_{\mathrm{ent}}^{(E)} \, U_{\mathrm{rot}}^{(\ell)}(\mathbf{x}, \boldsymbol{\theta}_{\ell}) \right] |0\rangle^{\otimes n_q}.$$

---

## 4. Open-System Kraus Noise Channels & Bell-State Parity Probe

### 4.1 Simulated Noise Channels (`adaptive_qnn.py` L190–228)
During noisy validation on `default.mixed`, single-qubit Kraus completely positive trace-preserving (CPTP) maps $\mathcal{E}_p(\rho) = \sum_k K_k \rho K_k^\dagger$ are inserted after each qubit's $R_X, R_Y, R_Z$ block and on both control and target wires immediately after each $\mathrm{CNOT}$:
- **Depolarizing (`DepolarizingChannel`):** $\mathcal{E}_p^{\mathrm{dep}}(\rho) = (1 - p)\rho + \frac{p}{3}(X\rho X + Y\rho Y + Z\rho Z)$.
- **Amplitude Damping (`AmplitudeDamping`):** $K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1-p} \end{pmatrix},\; K_1 = \begin{pmatrix} 0 & \sqrt{p} \\ 0 & 0 \end{pmatrix}$.
- **Phase Damping (`PhaseDamping`):** $K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1-p} \end{pmatrix},\; K_1 = \begin{pmatrix} 0 & 0 \\ 0 & \sqrt{p} \end{pmatrix}$.
- **Bit Flip (`BitFlip`):** $K_0 = \sqrt{1 - p}\,I,\; K_1 = \sqrt{p}\,X$.
- **Combined Mixed Preset (`combined`):** Sequential composition of depolarizing ($0.5p$), amplitude damping ($0.3p$), and phase damping ($0.2p$).

For a circuit of $L$ layers yielding noisy density operator $\rho_a(\mathbf{x}; \boldsymbol{\theta}, p)$, ideal vs. noisy state fidelity is evaluated on Aer `density_matrix` (`hardware_simulator.py`) via Uhlmann–Jozsa fidelity:
$$\mathcal{F}(\rho_{\mathrm{ideal}}, \rho_{\mathrm{noisy}}) = \left(\operatorname{Tr}\sqrt{\sqrt{\rho_{\mathrm{ideal}}}\,\rho_{\mathrm{noisy}}\,\sqrt{\rho_{\mathrm{ideal}}}}\right)^2.$$

### 4.2 Two-Qubit Bell-State Parity Probe & Channel Non-Identifiability (`noise_aware_drq.py` L114–188)
The probe prepares $|\Phi^+\rangle = \mathrm{CNOT}_{0,1}(H_0 \otimes I_1)|00\rangle$ with noise channel $\mathcal{E}_p$ applied to both wires after $H_0$ and after $\mathrm{CNOT}_{0,1}$, and measures $\langle Z_0 Z_1 \rangle = \operatorname{Tr}[\rho_{\mathrm{probe}} (Z \otimes Z)]$. Under pure depolarizing rounds, parity decays as $(1 - \frac{4}{3}p)^4$, giving the scalar estimator:
$$\hat{p}_{\mathrm{eff}} = \mathrm{clip}\!\left(\frac{3}{4}\left(1 - \left[\mathrm{clip}(\langle Z_0 Z_1 \rangle, 0, 1)\right]^{1/4}\right),\, 0,\, 1\right).$$
Because $(Z \otimes Z)$ commutes with phase-flip / phase-damping errors after Bell preparation, pure phase damping yields $\langle Z_0 Z_1 \rangle = 1.0 \implies \hat{p}_{\mathrm{eff}} = 0$ regardless of physical dephasing rate $p > 0$, proving non-identifiability from single-basis parity.

---

## 5. Multi-Qubit Measurement, Classical Layer & Binary Cross-Entropy Loss

### 5.1 Measurement & Learnable Ensemble Readout (`adaptive_qnn.py` L234–302)
Expected Pauli-$Z$ polarization vector $\mathbf{e}(\mathbf{x}) \in [-1, 1]^{n_q}$ has components:
$$e_i(\mathbf{x}; \boldsymbol{\theta}, p) = \operatorname{Tr}\!\big[\rho_a(\mathbf{x}; \boldsymbol{\theta}, p)\, Z_i\big], \qquad i = 0, \dots, n_q - 1.$$
Positive $L_1$-normalized ensemble weights $\mathbf{w}_{\mathrm{meas}} \in \mathbb{R}^{n_q}$ and scalar bias $b \in \mathbb{R}$ produce the scalar expectation and logit ($\kappa = \text{logit\_scale} = 3.0$):
$$\tilde{w}_i = \frac{|w_{\mathrm{meas}, i}|}{\sum_{j=0}^{n_q - 1} |w_{\mathrm{meas}, j}| + 10^{-8}}, \qquad \bar{e}(\mathbf{x}) = \sum_{i=0}^{n_q - 1} \tilde{w}_i e_i(\mathbf{x}), \qquad \eta(\mathbf{x}) = \kappa\big(\bar{e}(\mathbf{x}) + b\big).$$
Predicted probability for positive class $y=1$ is $P(y=1 \mid \mathbf{x}) = \sigma(\eta(\mathbf{x})) = (1 + e^{-\eta(\mathbf{x})})^{-1}$, with decision threshold $P \ge 0.5 \iff \eta(\mathbf{x}) \ge 0$.

### 5.2 Aligned Classification Loss (Clean Training Stage)
For binary target $y \in \{0, 1\}$ mapped to signed label $y_{\pm} = 2y - 1 \in \{-1, +1\}$, clean training minimizes mini-batch Adam ($B=16$, $\mathrm{lr}=0.06$, epochs $\le 25$, patience $= 8$) over $(\boldsymbol{\theta}, \mathbf{w}_{\mathrm{meas}}, b)$ using exact PennyLane `autograd`/`backprop`:
$$\mathcal{L}_{\mathrm{BCE}}(\boldsymbol{\theta}, \mathbf{w}_{\mathrm{meas}}, b) = \frac{1}{|B|} \sum_{(\mathbf{x}, y) \in B} \mathrm{logaddexp}\!\big(0,\, -y_{\pm}\,\eta(\mathbf{x})\big) = -\frac{1}{|B|} \sum_{(\mathbf{x}, y) \in B} \ln P(y \mid \mathbf{x}).$$

---

## 6. Canonical Circuit Resource Accounting & Hard Feasibility Constraints

Defined identically across [resource_optimizer.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/optimization/resource_optimizer.py), [controller.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/optimization/controller.py), and [adaptive_qnn.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/adaptive_circuits/adaptive_qnn.py) (`v2.0-canonical-dag`):
- **Single-qubit rotation gates:** $G_{1Q}(a) = 3 n_q L$.
- **Two-qubit CNOT gates:** $G_{2Q}(a) = 0$ (`none`), $(n_q - 1)L$ (`linear`), $n_q L$ (`circular`), for $n_q > 1$.
- **Total logical gates:** $G_{\mathrm{tot}}(a) = G_{1Q}(a) + G_{2Q}(a)$.
- **Total trainable parameters:** $P_{\mathrm{tot}}(a) = \underbrace{3 n_q L}_{\text{circuit rotations}} + \underbrace{(n_q + 1)}_{\mathbf{w}_{\mathrm{meas}} + b}$.
- **Logical Circuit Depth $D(a)$ (Exact ASAP DAG Scheduler):** Track free cycle time $t_q$ on each wire initialized to $0$. Per block $\ell$: single-qubit parallel rotations advance $t_q \leftarrow t_q + 3$; each $\mathrm{CNOT}_{c,t}$ advances $t_c, t_t \leftarrow \max(t_c, t_t) + 1$. Then $D(a) = \max_q t_q$. In closed form for the tested $L \ge 1$ topologies:
  - $n_q \in \{2,4\},\, E=\text{none}$: $D = 3L$.
  - $n_q = 2,\, E=\text{linear}$: $D = 4L$; $n_q = 2,\, E=\text{circular}$: $D = 5L$.
  - $n_q = 4,\, E=\text{linear}$: $D = 1 + 5L$ (`6, 11, 21, 31`); $n_q = 4,\, E=\text{circular}$: $D = 7L$ (`7, 14, 28, 42`).
- **Hard Resource Budget Feasibility (`is_architecture_feasible`):**
  $$\mathcal{A}_{\mathrm{feas}} = \big\{ a \in \mathcal{A} \;\big|\; n_q(a) \le n_q^{\max},\; D(a) \le D_{\mathrm{cap}},\; G_{2Q}(a) \le G_{2Q,\mathrm{cap}},\; G_{\mathrm{tot}}(a) \le G_{\mathrm{tot,cap}},\; P_{\mathrm{tot}}(a) \le P_{\mathrm{cap}} \big\},$$
  with Protocol v3.1 constants $(n_q^{\max}, D_{\mathrm{cap}}, G_{2Q,\mathrm{cap}}, G_{\mathrm{tot,cap}}, P_{\mathrm{cap}}) = (4, 35, 24, 100, 80)$. Under canonical ASAP DAG accounting, 4-qubit `L6_circular` ($D=42 > 35$) is excluded from $\mathcal{A}_{\mathrm{feas}}$ ($|\mathcal{A}_{\mathrm{feas}}|=11$ for $n_q=4$, $12$ for $n_q=2$).

---

## 7. Resource-Aware Multi-Objective Architecture Selection (`controller.py`)

Using clean-trained candidate checkpoints evaluated on $\mathcal{D}_{\mathrm{val}}$ under simulated noise probability $p$ (`default.mixed`), normalized resource penalties and relative noise robustness loss are:
$$G_{\mathrm{norm}}(a) = \min\!\left(1,\, \frac{G_{2Q}(a)}{G_{\max}}\right), \qquad D_{\mathrm{norm}}(a) = \min\!\left(1,\, \frac{D(a)}{D_{\max}}\right),$$
$$L_{\mathrm{robust}}(a; p) = \frac{\big| L_{\mathrm{val}}(a; p) - L_{\mathrm{val}}(a; 0) \big|}{\big| L_{\mathrm{val}}(a; 0) \big| + 10^{-6}},$$
with $(G_{\max}, D_{\max}) = (24.0, 35.0)$ and $(\lambda_g, \lambda_d, \lambda_r) = (0.15, 0.10, 0.20)$. The proposed **`objective_adaptive`** controller solves:
$$a^*(p) = \arg\min_{a \in \mathcal{A}_{\mathrm{feas}}} J(a; p) = \arg\min_{a \in \mathcal{A}_{\mathrm{feas}}} \Big[ L_{\mathrm{val}}(a; p) + \lambda_g G_{\mathrm{norm}}(a) + \lambda_d D_{\mathrm{norm}}(a) + \lambda_r L_{\mathrm{robust}}(a; p) \Big],$$
breaking ties deterministically by $(L_{\mathrm{val}}(a; p), G_{2Q}(a), D(a), \text{arch\_id})$.

---

## 8. Implemented Computational Complexity vs. Unimplemented Extensions

### 8.1 Verified Implemented Complexity
- **Candidate Library Training Cost (Amortized Search Cost):** Training $|\mathcal{A}|=12$ architectures independently over $E_{\mathrm{ep}}$ epochs and $N_{\mathrm{train}}$ samples scales as $O\!\big(N_{\mathrm{train}}\, E_{\mathrm{ep}} \sum_{a \in \mathcal{A}} L_a \cdot \text{sim\_cost}(n_q)\big)$, where classical density/statevector simulation scales exponentially as $O(2^{n_q})$ (pure state) or $O(4^{n_q})$ (mixed density matrix during noisy evaluation).
- **Selected Inference Cost:** Evaluating the chosen $a^*(p)$ scales with $L_{a^*(p)}$ and $G_{2Q}(a^*(p))$; pruning CNOTs reduces two-qubit gate errors and transpiled depth during deployment, **distinct from** the full 12-candidate offline search time.

### 8.2 Unimplemented Theoretical Extensions (Explicitly Not Executed)
The following concepts discussed in background literature are **NOT** implemented in the verified benchmark codebase and must not be claimed as implemented results:
1. **End-to-End Noise-Aware Gradient Training:** Joint training on `default.mixed` or hardware shot-noise SPSA/parameter-shift gradients with concurrent differentiable architecture weights (DARTS-style continuous relaxation).
2. **Full Pauli Process / Shadow Tomography Calibration:** Multi-basis $(XX, YY, ZZ)$ Bell or randomized benchmarking channel tomography capable of distinguishing depolarizing from phase/amplitude damping.
3. **Live Cloud IBM Quantum Hardware Execution & Real-Time QPU Queue Scheduling.**
