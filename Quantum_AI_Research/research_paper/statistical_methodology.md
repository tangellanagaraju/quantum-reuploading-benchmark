# Statistical Methodology and Experimental Evaluation Framework

**Researcher:** Tangella Nagaraju  
**Research Title:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Architecture:** NA-ADR-HQNN  
**Protocol Version:** `v2.0.0-frozen` (Commit `da79153`)

---

## 1. Experimental Design and Unit of Analysis

All comparative experiments follow a strictly matched, paired evaluation design. To ensure total reproducibility and prevent selection bias or data snooping:
- **Experimental Unit:** An independent model execution evaluated on a stratified validation split of an authentic benchmark dataset ($60\%$ train, $20\%$ validation, $20\%$ held-out test).
- **Repetitions:** $S = 5$ independent random initialization seeds (`[42, 123, 2024, 2025, 2026]`) shared identically across all models, ensuring exact paired alignment.
- **Controlled Noise Sweep:** Physical Kraus depolarizing noise evaluated across $P = 6$ discrete error probabilities:
  $$p \in \{0.000, 0.001, 0.005, 0.010, 0.020, 0.050\}$$

---

## 2. Primary and Secondary Hypotheses

### Primary Research Hypotheses ($H_1$)
- **$H_{1,1}$ (Noiseless Non-Inferiority):** In the ideal simulation limit ($p=0.0$), the proposed adaptive architecture maintains non-inferior classification performance compared to a globally fixed-depth universal classifier ($L=4$, Pérez-Salinas 2020) within an equivalence margin $\delta = 0.05$:
  $$H_0: \mu_{\mathrm{diff}} < -\delta \quad \text{vs.} \quad H_1: \mu_{\mathrm{diff}} \ge -\delta$$
- **$H_{1,2}$ (Moderate Noise Superiority):** Under moderate physical noise ($p = 0.010$), the proposed architecture achieves statistically superior Macro F1 compared to fixed-depth baselines due to adaptive circuit compression:
  $$H_0: \mu_{\mathrm{diff}} \le 0 \quad \text{vs.} \quad H_1: \mu_{\mathrm{diff}} > 0$$
- **$H_{1,3}$ (Severe Noise Resilience):** Under severe physical noise ($p \ge 0.020$), complete entanglement decoupling eliminates dominant two-qubit Kraus gate errors, achieving strictly superior Macro F1:
  $$H_0: \mu_{\mathrm{diff}} \le 0 \quad \text{vs.} \quad H_1: \mu_{\mathrm{diff}} > 0$$

### Secondary Resource Efficiency Hypothesis ($H_2$)
- **$H_2$ (Two-Qubit Gate Overhead Reduction):** The proposed noise-aware adaptation yields a significant reduction in two-qubit CNOT gate execution count ($G_{\mathrm{CNOT}}$) across noise conditions:
  $$H_0: \mu_{\Delta G} \ge 0 \quad \text{vs.} \quad H_1: \mu_{\Delta G} < 0$$

---

## 3. Parametric and Non-Parametric Test Procedures

1. **Normality Assessment:** The Shapiro-Wilk test is applied to all paired difference vectors $\Delta_i = y_{i, \mathrm{proposed}} - y_{i, \mathrm{baseline}}$. Where normality is not rejected ($p \ge 0.05$), Student's paired $t$-test is reported:
   $$t = \frac{\bar{\Delta}}{s_{\Delta} / \sqrt{n}}, \quad \nu = n - 1$$
2. **Non-Parametric Wilcoxon Signed-Rank Test:** For conditions exhibiting non-normal or skewed difference distributions, Wilcoxon signed-rank tests are computed:
   $$W = \min(W^+, W^-), \quad W^+ = \sum_{d_i > 0} R_i$$
3. **Paired Sign-Flip Permutation Testing:** To guard against small-sample distributional distortions, exact paired permutation testing ($B = 2000$ sign-flip Monte-Carlo samples) computes non-parametric $p$-values.

---

## 4. Multiple Comparison Adjustments

To strictly control the Family-Wise Error Rate (FWER) across the family of noise levels ($M = 6$), raw $p$-values are adjusted using the step-down **Holm-Bonferroni** procedure:
$$p_{(k)}^{\mathrm{Holm}} = \min\left(1, \max_{j \le k} (M - j + 1) p_{(j)}\right)$$
In addition, Bonferroni corrections and False Discovery Rate (FDR Benjamini-Hochberg) values are documented to ensure full transparency.

---

## 5. Standardized Effect Sizes and Bootstrap Confidence Intervals

1. **Cohen's $d_z$ (Paired Effect Size):**
   $$d_z = \frac{\bar{\Delta}}{s_{\Delta}}$$
   Interpreted using Cohen's benchmarks: $|d_z| \ge 0.2$ (small), $|d_z| \ge 0.5$ (medium), $|d_z| \ge 0.8$ (large).
2. **Matched-Pairs Rank-Biserial Correlation ($r_{\mathrm{rb}}$):**
   $$r_{\mathrm{rb}} = \frac{W^+ - W^-}{W^+ + W^-}$$
3. **Paired Percentile Bootstrap Confidence Intervals:** 95% confidence intervals are computed from $B = 2000$ bootstrap resamples of the difference vector, strictly preserving the paired dependencies.
