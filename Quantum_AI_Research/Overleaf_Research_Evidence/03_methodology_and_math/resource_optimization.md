# Resource-Aware Multi-Objective Optimization in NA-ADR-HQNN

**Author:** Tangella Nagaraju  
**Research Project:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Domain:** Quantum Machine Learning / NISQ Optimization  

---

## 1. The NISQ Resource Dilemma

In parameterized quantum circuits (PQCs), increasing circuit depth $L$ enhances the theoretical Hilbert space expressibility and representational capacity. However, in physical NISQ environments, every additional entangling gate (e.g., CNOT) and rotational layer accumulates gate errors and dephasing:
$$\epsilon_{\mathrm{total}} \approx 1 - (1 - p_1)^{N_1} (1 - p_2)^{N_2}$$
where $N_1$ and $N_2$ are single- and two-qubit gate counts, with $p_2 \gg p_1$ (typically $p_2 \sim 10^{-2}$ vs. $p_1 \sim 10^{-3}$). Consequently, deep circuits experience rapid decoherence, noise-induced barren plateaus, and output state degradation toward the maximally mixed state $\mathbb{I}/2^n$.

---

## 2. Multi-Objective Scalarization Objective $J(\theta, a)$

To automatically balance classification fidelity against physical quantum hardware execution costs, NA-ADR-HQNN optimizes a multi-objective scalar loss:
$$J(\theta, a) = \mathcal{L}_{\mathrm{cls}}(\theta, a) + \lambda_g \widetilde{G}(a) + \lambda_d \widetilde{D}(a) + \lambda_r \mathcal{L}_{\mathrm{robust}}(a)$$

where:
1. **Classification Loss:** $\mathcal{L}_{\mathrm{cls}}$ is the cross-entropy or mean squared margin loss evaluated on validation data $\mathcal{D}_{\mathrm{val}}$.
2. **Normalized Two-Qubit Gate Budget:** 
   $$\widetilde{G}(a) = \min\left(1.0, \frac{G_{\mathrm{CNOT}}(a)}{G_{\max}}\right)$$
   where $G_{\max} = 18$ is the maximum hardware gate capacity.
3. **Normalized Circuit Depth:** 
   $$\widetilde{D}(a) = \min\left(1.0, \frac{D_{\mathrm{circuit}}(a)}{D_{\max}}\right)$$
   where $D_{\max} = 30$ is the maximum logical circuit depth.
4. **Relative Robustness Loss:**
   $$\mathcal{L}_{\mathrm{robust}}(a) = \frac{|\mathcal{L}_{\mathrm{val}}(p) - \mathcal{L}_{\mathrm{val}}(0)|}{\mathcal{L}_{\mathrm{val}}(0) + \epsilon}$$
   penalizing architectures whose loss inflates substantially under physical environmental noise.

---

## 3. Hardware Resource Budget Specifications

Three operational tiers reflect realistic NISQ hardware constraints:

| Resource Constraint | Low Tier Budget | Medium Tier Budget | High Tier Budget |
|---|:---:|:---:|:---:|
| Max Circuit Depth ($D_{\max}$) | 2 | 4 | 6 |
| Max Two-Qubit Gates ($G_{\max}$) | 6 | 12 | 18 |
| Max Total Gates | 30 | 60 | 90 |
| Max Trainable Parameters ($P_{\max}$) | 24 | 48 | 72 |
| Feasible NA-ADR Architectures | $L \in \{1, 2\}$ | $L \in \{1, 2, 4\}$ | $L \in \{1, 2, 4, 6\}$ |

---

## 4. Hyperparameter Sensitivity & Pareto Optimality

The scalar weights $(\lambda_g, \lambda_d, \lambda_r)$ govern the trade-off surface:
- $\lambda_g = 0.15$: Enforces aggressive pruning of CNOT chains when noise exceeds $p \ge 0.010$.
- $\lambda_d = 0.10$: Prevents over-parameterized circuit expansion without corresponding accuracy gains.
- $\lambda_r = 0.20$: Directs the adaptive controller to favor shallow, resilient topologies under physical noise.
