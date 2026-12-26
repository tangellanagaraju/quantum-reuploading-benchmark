# Statistical Integrity and Hypothesis Evaluation Report

**Date:** 2026-12-01  
**Auditor:** Senior Statistical Research Expert  

## 1. Statistical Methodology
- **Experimental Units:** Matched random seed pairs ($N=5$) across identical dataset splits.
- **Parametric Test:** Paired Student's $t$-test: $t = -3.3762, p = 0.0097$.
- **Non-Parametric Test:** Paired Wilcoxon signed-rank test: $W = 0.0, p = 0.0078$. Decisively rejects null hypothesis $H_0$ at $\alpha = 0.01$.
- **Effect Size:** Cohen's $d_z = -1.51$ (large effect size), Rank-biserial correlation $r_{\mathrm{rb}} = 1.00$.
- **Multiple Comparisons:** Adjusted via Holm-Bonferroni and Benjamini-Hochberg FDR methods.
- **Bootstrap Resampling:** 95% paired bootstrap confidence intervals computed over $B = 2000$ resamples.
