# Research Highlights

- **AdaptiveDRQ Framework:** Designed an $\mathcal{O}(1)$ online noise-aware architecture for hybrid quantum-classical neural networks that dynamically adjusts circuit depth and prunes entangling gates based on physical noise rates.
- **Resource-Constrained Gate Reduction:** Achieves up to an 81.25% reduction in total gate overhead and 100% elimination of two-qubit CNOT gates in severe noise regimes ($p \ge 0.02$) while preserving diagnostic classification accuracy.
- **Controlled Density Matrix Benchmarks:** Validated across Wisconsin Breast Cancer, Two Moons, and Circles under physical Kraus depolarizing noise ($p \in [0.0, 0.05]$) on PennyLane's `default.mixed` simulator.
- **Rigorous 15-Run Ablation Suite:** Proves that forcibly maintaining CNOT gates under severe noise causes balanced accuracy to collapse to 0.5233, whereas decoupled single-qubit rotations maintain 0.6255 accuracy.
- **Statistically Significant Resilience:** Pre-registered parametric ($t = -3.3762, p = 0.0097$) and non-parametric Wilcoxon tests ($W = 0.0, p = 0.0078$) confirm statistically significant performance advantages over fixed-depth baselines under physical noise.
