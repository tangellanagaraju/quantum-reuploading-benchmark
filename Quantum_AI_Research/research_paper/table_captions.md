# Publication Table Captions (Tables 1–15)

**Researcher:** Tangella Nagaraju  
**Research Title:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Proposed Architecture:** NA-ADR-HQNN

---

- **Table 1: Benchmark Dataset Characteristics and Dimensionality.** Detailed description of sample sizes, raw feature counts, PCA-reduced qubit dimensions, and class ratios for Wisconsin Breast Cancer, Two Moons, and Concentric Circles.
- **Table 2: Experimental Hyperparameters and Benchmarking Protocol.** Specification of stratified data splitting, random seeds, simulation backends, noise rates, and multi-objective penalty weights ($\lambda_g, \lambda_d, \lambda_r$).
- **Table 3: Classical Machine Learning Baselines Across Feature Spaces.** Mean and standard deviation of accuracy and Macro F1 across 6 classical algorithms evaluated on full (30D) and PCA-reduced (4D) features.
- **Table 4: Quantum Machine Learning Baselines Under Noiseless Conditions.** Evaluation of VQC, FixedDRQ ($L \in \{1, 2, 4, 6\}$), Non-Entangling, and Single-Encoding models at $p=0.0$.
- **Table 5: Proposed NA-ADR-HQNN vs Fixed-Depth Baseline Across Physical Noise.** Primary empirical comparison showing accuracy, Macro F1, and CNOT savings across $p \in [0.000, 0.050]$.
- **Table 6: Comprehensive Physical Noise Robustness Sweeps.** Multi-channel performance breakdown under depolarizing, amplitude damping, phase damping, and readout errors.
- **Table 7: Quantum Resource Overhead and Gate Accounting.** Gate counts, rotation counts, two-qubit CNOT counts, and parameter counts across circuit depths.
- **Table 8: 12-Variant Systematic Ablation Suite Under Varying Noise.** Validation Macro F1, gate counts, and depths for variants A0 through A11.
- **Table 9: Parametric and Non-Parametric Paired Hypothesis Tests.** Paired $t$-test statistics, Wilcoxon signed-rank statistics, raw $p$-values, and Holm-adjusted $p$-values.
- **Table 10: Standardized Effect Sizes and 95% Bootstrap Confidence Intervals.** Cohen's $d_z$, rank-biserial correlations, and 95% bootstrap confidence intervals for paired differences.
- **Table 11: Qubit and Circuit Depth Scalability Metrics.** Empirical gate counts, latency per sample, and epoch times across $n \in \{4, 6, 8\}$ qubits and layers $L \in \{1, 2, 4\}$.
- **Table 12: Finite Measurement Shot Convergence Analysis.** Classification metrics under shot budgets $N_{\mathrm{shots}} \in \{512, 1024, 4096, \infty\}$.
- **Table 13: Computational and Memory Cost Breakdown.** Training times, parameter counts, inference latency, and simulation memory requirements.
- **Table 14: Formal Assessment of Predefined Research Hypotheses.** Systematic review and verdict for hypotheses $H_{1,1}, H_{1,2}, H_{1,3}$, and $H_2$.
- **Table 15: Comparative Analysis Against Closely Related Literature.** Qualitative comparison against Pérez-Salinas (2020), Schuld (2020), Wang (2021), and Du (2022).
