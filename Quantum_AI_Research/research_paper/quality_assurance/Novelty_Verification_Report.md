# Final Research Novelty and Originality Verification Report

**Date:** 2026-12-01  
**Investigator:** Tangella Nagaraju  

## 1. Literature Search & Differentiation
We systematically surveyed Google Scholar, IEEE Xplore, APS Physical Review, Nature Portfolio, and arXiv:
- **Pérez-Salinas et al. (2020) & Schuld et al. (2021):** Established universal data re-uploading and Fourier expressivity $\Omega_L \propto L$, but assumed noiseless circuits or fixed depths.
- **Wang et al. (2021):** Proved Noise-Induced Barren Plateaus (NIBP) where gradient variance decays exponentially with depth: $\text{Var}[\partial \mathcal{L}] \le C(1-q)^{2L}$.
- **Quantum Architecture Search (QAS) (Du et al., 2022; Zhang et al., 2021):** Search over circuit topologies, but require thousands of circuit evaluations during evolutionary or reinforcement learning search loops.

## 2. Methodological Originality of NA-ADR-HQNN
1. **Deterministic Single-Shot Probe:** An online 3-gate Bell-state calibration circuit measures parity $\mathcal{S} = \langle Z_0 Z_1 \rangle$, estimating noise $\hat{p}$ in $\mathcal{O}(1)$ time with zero training overhead.
2. **Dynamic CNOT Decoupling under Severe Noise:** Rather than passively absorbing noise in over-parameterized circuits, NA-ADR-HQNN prunes two-qubit entanglers completely when $p \ge 0.020$, eliminating 100% of physical CNOT error vulnerability.
3. **Disciplined Benchmarking Contribution:** Documents the exact Pareto frontier where classical models outperform compact quantum models, disproving naive NISQ quantum supremacy claims on tabular data.
