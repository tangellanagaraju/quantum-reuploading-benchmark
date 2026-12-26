# Statistical Protocol Review & Amendment (Phase 13B)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-01  
**Audit Scope:** Task 7 — Eliminating Post-Hoc/Unsupported Non-Inferiority Framing and Separating Dependent vs. Independent Data Regimes.

---

## 1. Critical Statistical Issues Corrected from Protocol v3.0

1. **Undefined Non-Inferiority Margin:**
   - Protocol v3.0 (`REVISED_EXPERIMENTAL_PROTOCOL.md` Section 2) framed Hypothesis $H_1$ using *"non-inferior or superior Macro F1"* without pre-specifying an equivalence / non-inferiority margin ($\Delta_{\mathrm{NI}}$) or performing a one-sided TOST / non-inferiority interval test.
   - **Rule Enforced:** Never claim "non-inferiority" solely from a statistically non-significant difference ($p \ge 0.05$). Under limited sample size ($n=10$ seeds), $p \ge 0.05$ reflects **absence of evidence / low power**, not evidence of equivalence.
2. **Repeated-Holdout Dependence on Fixed Real Dataset (`breast_cancer`):**
   - `breast_cancer` has one fixed corpus ($N=569$); varying `seed` across `10` splits draws overlapping `60/20/20` holdout subsets. Consequently, across-seed differences $\Delta_k = \mathrm{F1}_{\mathrm{policy}, k} - \mathrm{F1}_{\mathrm{baseline}, k}$ are **positively correlated**, violating strict i.i.d. variance assumptions of standard paired $t$-tests and Wilcoxon signed-rank tests (tending to underestimate standard errors and inflate Type I error unless Nadeau–Bengio variance correction is applied).
   - Conversely, **`moons`** and **`circles`** pass `random_state=seed` directly to `make_moons` / `make_circles`, producing **10 genuinely independent synthetic dataset realizations**.
3. **Post-Hoc Hypothesis Integrity:**
   - Protocol v3.1 explicitly preserves the v3.0 amendment history and documents adjustments transparently as **Protocol v3.1 Amendments (Post-Pilot Audit, Pre-Full-Execution, Prior to Test Unlock)**. No post-hoc observation from `results_v2/pilot/` or the 4 partial `full` shards is presented as a pre-registered hypothesis.

---

## 2. Amended Statistical Analysis Plan (Protocol v3.1)

| Dataset | Sampling Structure | Primary Inference Regime | Secondary / Sensitivity Reporting |
|---|---|---|---|
| **`breast_cancer`** ($N=569$) | **10 correlated repeated holdout splits** of one fixed dataset | **Paired descriptive summaries** (`mean ± SD`, median, IQR, min–max across splits) + **paired split-level bootstrap 95% intervals** ($B=2000$) explicitly flagged as *split-resampling uncertainty conditional on the $N=569$ dataset* | Any paired Wilcoxon / $t$ statistics labeled **exploratory sensitivity only** (unadjusted for cross-split overlap) |
| **`moons`** ($N=200$) & **`circles`** ($N=200$) | **10 independent synthetic dataset draws** (`random_state=seed`) | **Exact paired descriptive summaries** + **2000-resample paired bootstrap 95% confidence intervals** for $\Delta\mathrm{Macro\,F1}$ and $\Delta\mathrm{CNOT}$ strictly within each `(dataset, noise_rate)` cell | Two-sided paired Wilcoxon signed-rank + Holm–Bonferroni correction across the 5 noisy conditions $p \in \{0.001, 0.005, 0.010, 0.020, 0.050\}$ (no pooling across noise rates) |

### Decision Rule for Practical Trade-Off Claims
Instead of ungrounded non-inferiority testing, Protocol v3.1 evaluates each policy along a **two-dimensional joint report** within every `(dataset, noise_rate)` cell:
1. **Effect Direction & Precision:** Mean paired difference $\overline{\Delta\mathrm{F1}}$ alongside its 95% paired bootstrap interval $[L, U]$. (E.g., if $[L, U]$ spans $[-0.03, +0.02]$, report the exact empirical uncertainty interval rather than claiming equivalence.)
2. **Resource Reduction:** Paired two-qubit gate savings ($\Delta\mathrm{CNOT}$, percentage reduction) and logical/transpiled depth reduction alongside **wall-clock selection & training cost trade-offs** (`COMPUTATIONAL_OVERHEAD_RESULTS.csv`).
