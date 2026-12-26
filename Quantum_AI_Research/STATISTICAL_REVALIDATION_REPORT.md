# Statistical Revalidation Report (Phase 13A)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-01  
**Status:** **PARTIAL** (Legacy statistical contradiction audited; per-cell paired revalidation pipeline verified on $n=2$ pilot; confirmatory $n=10$ full sweep **PENDING** user authorization)

---

## 1. Diagnosis of Legacy (v1) Statistical Contradictions

Inspection of the preserved v1 artifacts revealed severe statistical errors:
1. **Inverted Direction (`results/raw/hypothesis_test_results.json`):**
   - `mean_accuracy_adaptive = 0.729`, `mean_accuracy_fixed_drq = 0.8347`
   - `mean_difference = -0.1056`, 95% CI `[-0.1778, -0.0335]`
   - `t_statistic = -3.3762` (`t_p_value = 0.009697`), `wilcoxon_statistic = 0.0` (`wilcoxon_p_value = 0.007812`)
   - `"null_hypothesis_rejected": true`
   - **Scientific Defect:** That significant result proved the **baseline `FixedDRQ` outperformed `Adaptive` by +10.56%**, yet pre-correction summaries cited rejection of $H_0$ without noting the negative direction.
2. **Non-Significant / Collapsed Legacy Comparison (`results/tables/statistical_test_results.csv`):**
   - Paired comparison across `n_pairs = 5` at noise rates `0.0, 0.001, 0.005, 0.01, 0.02, 0.05` yielded `statistically_significant = False` on **all 6 rows** (`wilcoxon_p_value_raw >= 0.125`, `t_p_value_holm >= 0.5246`), while Macro F1 collapsed (`0.4765` vs `0.3211` at $p=0.05$) due to broken gradients (`CORR-02`) and label-sign inversion (`CORR-05`).
3. **Dependence / Pooling Hazard:** Pooling observations across correlated noise rates inflates sample count and violates paired independence.

---

## 2. Corrected Statistical Protocol (`configs/revised_protocol_v3.yaml`)

- **Independent Experimental Unit:** One `(dataset, seed)` paired block.
- **No Pooling Across Noise Rates:** All hypothesis tests compare `policy` vs `FixedDRQ_L4` strictly within each `(dataset, noise_rate)` cell.
- **Planned Confirmatory Inference ($n=10$ seeds):** Two-sided paired Wilcoxon signed-rank test + paired Student's $t$-test (with Shapiro-Wilk normality check), Holm-Bonferroni & Benjamini-Hochberg FDR multiple-comparison correction across noise rates, paired Cohen's $d_z$, and 95% paired bootstrap confidence intervals ($B=2000$).

---

## 3. Verified Pilot Revalidation Output (`results_v2/pilot/pilot_statistical_revalidation.csv`)

> **Important Scope Notice:** Pilot data uses **$n_{\mathrm{pairs}} = 2$** seeds (`[42, 123]`). All $t$-values and $p$-values below have $\mathrm{df} = 1$ and are strictly **exploratory sanity checks** (`inference_note`: *"Exploratory pilot only (n=2); confirmatory statistics require n=10 full sweep"*). When two seeds share nearly identical `mean_f1_diff` variance (e.g., identical discrete validation predictions), tiny $\sigma_{\mathrm{diff}}$ inflates exploratory $t$/$d_z$ — confirming why $n=2$ cannot support inferential claims.

| Dataset | Noise $p$ | Policy vs `FixedDRQ_L4` | Mean F1 (Policy) | Mean F1 (`FixedDRQ_L4`) | Mean $\Delta\mathrm{F1}$ | CNOT Reduction % | Exploratory Cohen's $d_z$ |
|---|---:|---|---:|---:|---:|---:|---:|
| `breast_cancer` | 0.000 | `objective_adaptive` | 0.9569 | 0.9617 | -0.0048 | **100.0%** (0 vs 12) | -0.1399 |
| `breast_cancer` | 0.005 | `objective_adaptive` | 0.9569 | 0.9617 | -0.0048 | **100.0%** (0 vs 12) | -0.1399 |
| `breast_cancer` | 0.020 | `objective_adaptive` | 0.9569 | 0.9617 | -0.0048 | **100.0%** (0 vs 12) | -0.1399 |
| `breast_cancer` | 0.050 | `objective_adaptive` | **0.9569** | 0.9519 | **+0.0050** | **100.0%** (0 vs 12) | +0.1469 |
| `breast_cancer` | 0.050 | `rule_based` | 0.9210 | 0.9519 | -0.0309 | 100.0% (0 vs 12) | -28.7002* |
| `moons` | 0.000 | `objective_adaptive` | 0.9875 | 0.9875 | 0.0000 | 0.0% (4 vs 4) | 0.0000 |
| `moons` | 0.005 | `objective_adaptive` | **0.9875** | 0.9875 | **0.0000** | **50.0%** (2 vs 4) | 0.0000 |
| `moons` | 0.020 | `objective_adaptive` | 0.9375 | 0.9875 | -0.0500 | 75.0% (1 vs 4) | -2262.03* |
| `moons` | 0.050 | `objective_adaptive` | 0.9374 | 0.9875 | -0.0501 | 100.0% (0 vs 4) | -753.07* |
| `moons` | 0.050 | `per_noise_val_tuned` | 0.9750 | 0.9875 | -0.0125 | 75.0% (1 vs 4) | -0.7071 |

*\*Near-zero difference variance across $n=2$ pilot seeds inflates single-df $t$ and $d_z$; requires $n=10$ paired seeds.*

---

## 4. Required Next Action

Await researcher approval to run the full 10-seed, 3-dataset (`breast_cancer`, `moons`, `circles`) experiment sweep (`results_v2/full/`) and compute confirmatory Wilcoxon signed-rank tests, Holm-Bonferroni / BH-FDR adjusted $p$-values, and 95% bootstrap CIs.
