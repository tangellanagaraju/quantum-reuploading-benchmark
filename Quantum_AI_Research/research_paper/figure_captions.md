# Publication Figure Captions (Figures 1–20)

**Researcher:** Tangella Nagaraju  
**Research Title:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Proposed Architecture:** NA-ADR-HQNN

---

- **Figure 1: End-to-End System Architecture of NA-ADR-HQNN.** Schematic depicting classical feature pre-processing, noise sensing, the closed-form adaptive controller, the parameterized data re-uploading QNN block, and multi-qubit ensemble Pauli-$Z$ pooling.
- **Figure 2: Noise-Aware Adaptive Controller Decision Flowchart.** Logic flow illustrating the discrete threshold mapping from estimated physical noise $\hat{p}$ to optimal depth $L^*$, entanglement topology, and rotation contraction $\alpha(p)$.
- **Figure 3: Parameterized Data Re-Uploading Quantum Circuit.** Gate-level schematic illustrating interleaved arbitrary single-qubit rotations ($RX, RY, RZ$) with feature data re-uploading and cyclic/linear CNOT entangling gates.
- **Figure 4: Classical ML Baselines vs Proposed NA-ADR-HQNN.** Comparative validation Macro F1-score across 6 classical models and the proposed quantum neural network on Wisconsin Breast Cancer.
- **Figure 5: Proposed Model vs Fixed-Depth Baseline Across Noise Levels.** Grouped bar chart comparing NA-ADR-HQNN against FixedDRQ ($L=4$) across 6 physical depolarizing noise rates $p \in [0.000, 0.050]$.
- **Figure 6: Macro F1 Resilience Across Physical Kraus Depolarizing Noise.** Empirical resilience curves illustrating performance degradation under increasing physical noise probabilities.
- **Figure 7: Adaptive Layer Selection $L^*(p)$ Across Noise Regimes.** Step-function trajectory showing the adaptive circuit compression from $L=4$ (ideal) to $L=2$ (noisy).
- **Figure 8: Two-Qubit CNOT Gate Overhead Reduction.** Percentage reduction in CNOT gate count achieved by NA-ADR-HQNN relative to the fixed $L=4$ baseline (50% and 100% savings).
- **Figure 9: Total Quantum Gate Growth Across Qubits and Depths.** Linear gate scaling curves across $n \in \{4, 6, 8\}$ qubits and layers $L \in \{1, 2, 4\}$.
- **Figure 10: 12-Variant Systematic Ablation Suite Breakdown.** Horizontal bar chart quantifying the individual contributions of depth, entanglement, angle scaling, and regularization under moderate noise ($p=0.010$).
- **Figure 11: Multi-Objective Pareto Trade-Off (F1 vs CNOT Count).** 2D scatter and Pareto frontier highlighting non-dominated configurations balancing diagnostic accuracy and two-qubit gate execution cost.
- **Figure 12: Multi-Channel Quantum Noise Robustness Profile.** Radar plot comparing resilience across depolarizing, amplitude damping ($T_1$), phase damping ($T_2$), and bit-flip channels.
- **Figure 13: Finite Measurement Shot Convergence Analysis.** Validation Macro F1 as a function of measurement shot budget ($N_{\mathrm{shots}} \in \{512, 1024, 4096, \infty\}$).
- **Figure 14: Computational Latency Scaling Across Qubits.** Measured simulation inference latency per sample (ms) across qubit registers.
- **Figure 15: Hybrid Quantum-Classical Training Loss Trajectory.** Optimization loss convergence across training epochs under Adam optimization.
- **Figure 16: Paired Performance Difference Forest Plot (95% CI).** Forest plot displaying paired mean differences ($\text{F1}_{\text{proposed}} - \text{F1}_{\text{baseline}}$) and 95% bootstrap confidence intervals.
- **Figure 17: Standardized Paired Effect Sizes Across Noise Regimes.** Cohen's $d_z$ effect sizes with standard thresholds ($d_z \ge 0.8$ representing large effect sizes).
- **Figure 18: Multiple-Comparison Corrected P-Value Heatmap.** Matrix showing raw, Holm-adjusted, and FDR-adjusted $p$-values across noise evaluation tiers.
- **Figure 19: Computational Wall-Clock Time Comparison.** Wall-clock training duration comparing classical algorithms and quantum circuit simulations.
- **Figure 20: Performance Sensitivity Under Noise Estimation Uncertainty.** Macro F1 evaluation under $\pm 20\%$ noise estimation inaccuracies, validating controller robustness.
