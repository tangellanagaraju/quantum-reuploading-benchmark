# Verified Mathematical Formulation — Code-Checked Line by Line (Phase 13E — Priority 7)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Audit Date:** 2026-12-02  
**Protocol Version:** `3.1-phase13c`  
**Verified Against Exact Source Files:**  
- [src/datasets/dataset_loader.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/datasets/dataset_loader.py)  
- [src/adaptive_circuits/adaptive_qnn.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/adaptive_circuits/adaptive_qnn.py)  
- [src/adaptive_circuits/noise_aware_drq.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/adaptive_circuits/noise_aware_drq.py)  
- [src/optimization/resource_optimizer.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/optimization/resource_optimizer.py)  
- [src/optimization/controller.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/optimization/controller.py)

---

## 1. Corrections Applied Over Prior [MATHEMATICAL_FORMULATION.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/MATHEMATICAL_FORMULATION.md)

Line-by-line cross-checking against runtime Python/PennyLane execution identified **three mathematical/notational inaccuracies** in [MATHEMATICAL_FORMULATION.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/MATHEMATICAL_FORMULATION.md) corrected here:
1. **Unordered CNOT Product Notation:** Previously written $\prod_{i=0}^{n_q-2} \mathrm{CNOT}_{i,i+1}$ while stating right-to-left matrix composition. Because adjacent CNOT gates do **not** commute, ordered circuit execution $\mathrm{CNOT}_{0,1}$ *then* $\mathrm{CNOT}_{1,2} \dots$ corresponds strictly to the right-to-left matrix product $\prod_{i=n_q-2}^{0} \mathrm{CNOT}_{i,i+1}$ (descending index left-to-right).
2. **`n_q = 2` Circular Entanglement Case:** Prior equation $U_{\mathrm{ent}}^{(\mathrm{circular})} = \prod_{i=0}^{n_q-1} \mathrm{CNOT}_{i, (i+1)\bmod n_q}$ matches `adaptive_qnn.py` **and** `CIRCUIT_RESOURCE_VERIFICATION.csv` cleanly (`n_q=2, L=1, circular` executes BOTH $\mathrm{CNOT}_{0,1}$ and $\mathrm{CNOT}_{1,0}$, yielding `2` CNOTs and ASAP DAG depth `5` — verified explicitly here).
3. **Role of `p` vs `p_eff` in Objective Function $J$:** Prior wording wrote $a^*(p) = \arg\min_a J(a; p)$ without clarifying that `controller.py` `objective_adaptive` **does not depend directly on scalar `p_eff`** — it optimizes exclusively over the measured noisy validation density-matrix loss $L_{\mathrm{val}}(a; \rho_p)$ evaluated on `default.mixed`, which is why `objective_adaptive` and `estimated_noise_adaptive` produce identical selections (`450/450`).

---

## 2. Leakage-Free Data Ingestion & Feature Scaling (`dataset_loader.py`)

Given raw dataset $\{(\mathbf{x}_n^{\mathrm{raw}}, y_n)\}_{n=1}^N$ partitioned into disjoint stratified sets $\mathcal{D}_{\mathrm{train}}, \mathcal{D}_{\mathrm{val}}, \mathcal{D}_{\mathrm{test}}$ ($60\% / 20\% / 20\%$), all fitted transforms depend **only** on $\mathcal{D}_{\mathrm{train}}$:
1. Standardization: $\tilde{\mathbf{x}} = (\mathbf{x}^{\mathrm{raw}} - \boldsymbol{\mu}_{\mathrm{train}}) \oslash \boldsymbol{\sigma}_{\mathrm{train}}$.
2. Dimension reduction when $d > n_q$ (`breast_cancer`: $30 \to 4$): $\mathbf{z} = \mathbf{W}_{\mathrm{PCA}}^{\top} \tilde{\mathbf{x}} \in \mathbb{R}^{n_q}$; otherwise $\mathbf{z} = \tilde{\mathbf{x}}$.
3. Angle rescaling fitted on $\mathcal{D}_{\mathrm{train}}$ into $[0, \pi]$:
   $$x_i = \pi \cdot \frac{z_i - z_{i,\min}^{\mathrm{train}}}{z_{i,\max}^{\mathrm{train}} - z_{i,\min}^{\mathrm{train}} + \epsilon}, \qquad i \in \{0, \dots, n_q - 1\}.$$

---

## 3. Data Re-Uploading Unitary & Gate Order (`adaptive_qnn.py`)

Let $\mathcal{H} = (\mathbb{C}^2)^{\otimes n_q}$, initial state $|0\rangle^{\otimes n_q}$, candidate $a = (L, E)$ with $L \in \{1, 2, 4, 6\}$, entanglement $E \in \{\text{none}, \text{linear}, \text{circular}\}$, rotation tensor $\boldsymbol{\theta} \in \mathbb{R}^{L \times n_q \times 3}$, and input scaling $\alpha > 0$ ($\alpha = 1.0$).

### 3.1 Parallel Single-Qubit Encoding + Rotation Block ($\ell \in \{0, \dots, L-1\}$)
On each wire $i \in \{0, \dots, n_q-1\}$, PennyLane applies `RX` then `RY` then `RZ` (right-to-left unitary composition):
$$U_{\mathrm{rot}}^{(\ell)}(\mathbf{x}, \boldsymbol{\theta}_\ell) = \bigotimes_{i=0}^{n_q-1} R_Z\!\big(\theta_{\ell,i,2}\big)\, R_Y\!\big(\alpha x_{i \bmod d_x} + \theta_{\ell,i,1}\big)\, R_X\!\big(\alpha x_{i \bmod d_x} + \theta_{\ell,i,0}\big).$$

### 3.2 Time-Ordered Entangling Operators ($n_q > 1$)
Using descending index product so rightmost gate executes first on the quantum register:
- **$E = \text{none}$:** $U_{\mathrm{ent}}^{(\text{none})} = I^{\otimes n_q}$, $G_{2Q} = 0$.
- **$E = \text{linear}$:**
  $$U_{\mathrm{ent}}^{(\text{linear})} = \mathrm{CNOT}_{n_q-2,\, n_q-1} \cdots \mathrm{CNOT}_{1,2}\,\mathrm{CNOT}_{0,1}, \qquad G_{2Q} = (n_q - 1)L.$$
- **$E = \text{circular}$:** Includes wrap-around $\mathrm{CNOT}_{n_q-1, 0}$ applied last after the linear chain (so even for $n_q=2$, BOTH $\mathrm{CNOT}_{0,1}$ and $\mathrm{CNOT}_{1,0}$ execute):
  $$U_{\mathrm{ent}}^{(\text{circular})} = \mathrm{CNOT}_{n_q-1,\,0}\, U_{\mathrm{ent}}^{(\text{linear})}, \qquad G_{2Q} = n_q L.$$

### 3.3 Ideal State & Unified Logit Readout (`adaptive_qnn.py`)
Clean statevector output $|\psi_a(\mathbf{x}; \boldsymbol{\theta})\rangle = \big[\prod_{\ell=L-1}^{0} U_{\mathrm{ent}}^{(E)} U_{\mathrm{rot}}^{(\ell)}(\mathbf{x}, \boldsymbol{\theta}_\ell)\big] |0\rangle^{\otimes n_q}$ yields per-wire expectations $e_i = \langle Z_i \rangle \in [-1, 1]$. With learnable ensemble weights $\mathbf{w}_{\mathrm{meas}} \in \mathbb{R}^{n_q}$, scalar bias $b \in \mathbb{R}$, and fixed logit scale $\kappa = 3.0$:
$$\tilde{w}_i = \frac{|w_{\mathrm{meas},i}|}{\sum_{j=0}^{n_q-1} |w_{\mathrm{meas},j}| + 10^{-8}}, \qquad \eta(\mathbf{x}) = \kappa\left(\sum_{i=0}^{n_q-1} \tilde{w}_i e_i(\mathbf{x}) + b\right), \qquad P(y=1 \mid \mathbf{x}) = \sigma(\eta(\mathbf{x})).$$
For $y \in \{0, 1\}$ mapped to $y_{\pm} = 2y - 1 \in \{-1, +1\}$, Adam ($\mathrm{lr}=0.06$, batch size $16$, $\le 25$ epochs, patience $8$) minimizes:
$$\mathcal{L}_{\mathrm{BCE}}(\boldsymbol{\theta}, \mathbf{w}_{\mathrm{meas}}, b) = \frac{1}{|B|} \sum_{(\mathbf{x}, y) \in B} \mathrm{logaddexp}\big(0,\; -y_{\pm}\eta(\mathbf{x})\big).$$

---

## 4. Open-System Kraus Noise Evaluation & Multi-Qubit Conservation (`default.mixed`)

Under noisy validation, each gate is followed by single-qubit CPTP Kraus channels $\mathcal{E}_p(\rho) = \sum_k K_k \rho K_k^\dagger$ (`DepolarizingChannel`, `AmplitudeDamping`, `PhaseDamping`, or `BitFlip` at physical noise probability $p$):
- After each qubit's $R_X, R_Y, R_Z$ triplet in block $\ell$, $\mathcal{E}_p$ acts on wire $i$.
- After each $\mathrm{CNOT}_{c,t}$, $\mathcal{E}_p$ acts independently on control wire $c$ and target wire $t$.
- Thus a candidate $a=(L, E)$ applies $n_q L$ post-rotation channel applications plus $2 G_{2Q}(a)$ post-CNOT channel applications, directly penalizing high-CNOT circuits whenever noise degrades $e_i(\mathbf{x}; \rho_p) = \operatorname{Tr}[\rho_a(\mathbf{x}; \boldsymbol{\theta}, p) Z_i]$.

---

## 5. Exact Canonical ASAP DAG Resource Accounting (`v2.0-canonical-dag`)

Verified across all `24/24` architectures against both `qml.specs` and Qiskit `circuit.depth()` (`CIRCUIT_RESOURCE_VERIFICATION.csv`):
- $G_{1Q}(a) = 3 n_q L$, $G_{2Q}(a) \in \{0,\, (n_q-1)L,\, n_q L\}$, $G_{\mathrm{tot}}(a) = G_{1Q}(a) + G_{2Q}(a)$.
- $P_{\mathrm{tot}}(a) = 3 n_q L + (n_q + 1)$.
- Initializing per-qubit finish times $t_q = 0$: per block $\ell$, $t_q \leftarrow t_q + 3$ ($\forall q$); then in gate order for each $\mathrm{CNOT}_{c,t}$, $t_c = t_t \leftarrow \max(t_c, t_t) + 1$. Canonical depth is $D(a) = \max_q t_q$:
  - $n_q=2$: `none` $= 3L$, `linear` $= 4L$, `circular` $= 5L$.
  - $n_q=4$: `none` $= 3L$, `linear` $= 1 + 5L$ (`6,11,21,31`), `circular` $= 7L$ (`7,14,28,42`).
- Feasibility filter $\mathcal{A}_{\mathrm{feas}}$ under Protocol v3.1 budget $(n_q^{\max}=4,\, D_{\mathrm{cap}}=35,\, G_{2Q,\mathrm{cap}}=24,\, G_{\mathrm{tot,cap}}=100,\, P_{\mathrm{cap}}=80)$ rejects 4-qubit `L6_circular` ($D=42 > 35$), leaving $|\mathcal{A}_{\mathrm{feas}}|=11$ on $n_q=4$ and $12$ on $n_q=2$.

---

## 6. Selection Controller Objectives (`controller.py`)

Let $\mathbf{L}_{\mathrm{val}}(\rho_p) = \{L_{\mathrm{val}}(a; \rho_p)\}_{a \in \mathcal{A}}$ denote empirical validation BCE losses under noise channel/rate $\rho_p$, and $\mathbf{L}_{\mathrm{val}}(\rho_0)$ clean validation losses. With $(G_{\max}, D_{\max}) = (24.0, 35.0)$ and $(\lambda_g, \lambda_d, \lambda_r) = (0.15, 0.10, 0.20)$:
$$G_{\mathrm{norm}}(a) = \min\!\left(1,\, \frac{G_{2Q}(a)}{G_{\max}}\right), \qquad D_{\mathrm{norm}}(a) = \min\!\left(1,\, \frac{D(a)}{D_{\max}}\right),$$
$$L_{\mathrm{robust}}(a; \rho_p) = \frac{\big| L_{\mathrm{val}}(a; \rho_p) - L_{\mathrm{val}}(a; \rho_0) \big|}{\big| L_{\mathrm{val}}(a; \rho_0) \big| + 10^{-6}},$$
$$a^*(\rho_p) = \arg\min_{a \in \mathcal{A}_{\mathrm{feas}}} \Big[ L_{\mathrm{val}}(a; \rho_p) + \lambda_g G_{\mathrm{norm}}(a) + \lambda_d D_{\mathrm{norm}}(a) + \lambda_r L_{\mathrm{robust}}(a; \rho_p) \Big].$$
**Exact Code Distinction:**
- **`objective_adaptive`** does **not** use scalar `p_eff` anywhere in computing $J(a; \rho_p)$ (`p_eff` is logged only). Noise awareness arises entirely from evaluating $L_{\mathrm{val}}(a; \rho_p)$ on the noisy validation channel.
- **`rule_based` / `estimated_rule_based`** ignore $J(a; \rho_p)$ and map `p_eff` deterministically via thresholds `{0.002, 0.015, 0.04}` to `{L4_linear, L2_linear, L2_none, L1_none}`, where Bell-probe $\hat{p}_{\mathrm{eff}} = \mathrm{clip}(\frac{3}{4}(1 - \mathrm{clip}(\langle Z_0 Z_1\rangle, 0, 1)^{1/4}), 0, 1)$ vanishes identically (`0.0`) under pure phase damping.

---

## 7. Protocol v3.2 & Stage E Pre-Test Freeze Addendum

Under frozen Protocol `v3.2` and Stage E held-out evaluation:
- For UCI `banknote_authentication` ($d = 4$, $n_q = 4$), PCA step (Section 2, item 2) is the exact identity map ($\mathbf{z} = \tilde{\mathbf{x}} \in \mathbb{R}^4$), with `StandardScaler` and `MinMaxScaler((0, \pi))` fitted exclusively on the deduplicated $N_{\mathrm{train}} = 808$ split (`1,348` unique rows after removing `24` exact duplicates).
- Penalty weights $(\lambda_g, \lambda_d, \lambda_r) = (0.15, 0.10, 0.20)$, budget caps $(D_{\max}=35, G_{\max}=24, P_{\max}=80)$, and all candidate weights across `480` frozen checkpoints remained bitwise invariant during Stage E (`X_test` inference used frozen validation decisions $a^*(\rho_p)$ only).
