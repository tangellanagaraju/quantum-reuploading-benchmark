# Independent Statistical Verification & Scope Audit (Phase 13E — Priority 4)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Audit Date:** 2026-12-02  
**Verified Against:** [results_v3_1/statistics/full_statistical_analysis_v3_1.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_1/statistics/full_statistical_analysis_v3_1.csv) (`144` rows) & [results_v3_1/tables/tab10_statistical_analysis.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_1/tables/tab10_statistical_analysis.csv)

---

## 1. Independent Recomputation Results (`n=10` Pairs Per Noise Rate)

An independent verification routine (`run_priority3_and_4_verification.py`) recomputed paired differences, `2,000`-resample paired bootstrap `95%` confidence intervals (`seed=42`), paired Cohen's $d_z$, exact two-sided Wilcoxon signed-rank $p$-values (`scipy.stats.wilcoxon`), Holm–Bonferroni adjusted $p$-values (`p_holm`), and Benjamini–Hochberg FDR $p$-values (`p_fdr_bh`) directly from [VALIDATION_PREDICTIONS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/VALIDATION_PREDICTIONS.csv) / policy pairings across all `144` comparisons vs. `FixedDRQ_L4`:

| Recomputed Quantity (`144` Policy $\times$ Dataset $\times$ Noise Rows) | Max Absolute Difference vs. `full_statistical_analysis_v3_1.csv` | Status |
|---|---:|---|
| Mean Paired Difference (`mean_f1_diff`) | **`0.0`** | **EXACT MATCH** |
| Bootstrap 95% CI Lower Bound (`f1_diff_ci95_low`) | **`1.7347e-17`** | **EXACT MATCH (IEEE-754 float64)** |
| Cohen's $d_z$ (`cohens_dz`) | **`0.0`** | **EXACT MATCH** |
| Holm-Adjusted $p$-value (`wilcoxon_p_holm`) | **`0.0`** | **EXACT MATCH** |
| Benjamini–Hochberg FDR $p$-value (`wilcoxon_p_fdr_bh`) | **`0.0`** | **EXACT MATCH** |

---

## 2. Key `objective_adaptive` vs. `FixedDRQ_L4` Statistical Findings (`n=10`, No Noise-Rate Pooling)

| Dataset (Independence Regime) | Noise $p$ | `objective_adaptive` F1 | `FixedDRQ_L4` F1 | Paired $\Delta\mathrm{F1}$ (`95%` CI) | CNOT Reduction | Cohen's $d_z$ | Raw $p$ | Holm $p$ |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **Breast Cancer** *(Repeated-Holdout Dependent)* | `0.000` | `0.9238` | `0.9398` | `-0.0160` `[-0.0359, +0.0022]` | `90.0%` | `-0.507` | `0.1602` | `0.5234` |
| **Breast Cancer** *(Repeated-Holdout Dependent)* | `0.010` | `0.9145` | `0.9416` | `-0.0270` `[-0.0432, -0.0122]` | `100.0%` | `-1.065` | `0.0137` | `0.0820` |
| **Breast Cancer** *(Repeated-Holdout Dependent)* | `0.020` | `0.9145` | `0.9413` | `-0.0268` `[-0.0426, -0.0121]` | `100.0%` | `-1.105` | `0.0137` | `0.0820` |
| **Breast Cancer** *(Repeated-Holdout Dependent)* | `0.050` | `0.9126` | `0.9208` | `-0.0083` `[-0.0263, +0.0115]` | **`100.0%`** | `-0.259` | `0.3223` | `0.5234` |
| **Circles** *(Independent Synthetic)* | `0.020` | `0.9875` | `0.9850` | `+0.0025` `[-0.0075, +0.0125]` | `75.0%` | `+0.135` | `1.0000` | `1.0000` |
| **Circles** *(Independent Synthetic)* | `0.050` | `0.9850` | `0.9875` | `-0.0025` `[-0.0150, +0.0100]` | **`100.0%`** | `-0.114` | `0.6250` | `1.0000` |
| **Two Moons** *(Independent Synthetic)* | `0.020` | `0.9650` | `0.9825` | `-0.0175` `[-0.0375, +0.0051]` | `70.0%` | `-0.492` | `0.1953` | `0.9766` |
| **Two Moons** *(Independent Synthetic)* | **`0.050`** | **`0.9172`** | **`0.9825`** | **`-0.0653` `[-0.0881, -0.0426]`** | `100.0%` | **`-1.716`** | **`0.0039`** | **`0.0234`** |

### Independent Comparison vs. Heuristic `rule_based` (Verified Additionally)
- **`breast_cancer` (`p=0.050`):** `objective_adaptive` (`0.9126`) exceeds `rule_based` (`0.8810`) by **`+0.0316`** (`95%` CI `[+0.0201, +0.0441]`, `wilcoxon_p_raw = 0.001953`, **`p_holm = 0.011719`**).
- **`moons` (`p=0.050`):** `objective_adaptive` (`0.9172`) exceeds `rule_based` (`0.8170`) by **`+0.1002`** (`95%` CI `[+0.0522, +0.1458]`, `wilcoxon_p_raw = 0.003906`, **`p_holm = 0.023438`**).

---

## 3. Mandatory Methodological Constraints on Inference

1. **No Pooled Parametric Tests Across Noise Rates:** Validly enforced (`6` separate noise strata, `n=10` pairs each, multiplicity corrected via Holm–Bonferroni and Benjamini–Hochberg).
2. **Repeated-Holdout Correlation on `breast_cancer` (`N=569`):** As established in [Nadeau & Bengio (2003)](https://doi.org/10.1023/A:1024068626366), repeated 60/20/20 partitions of the same `569` observations share training/validation overlap across seeds (`~19%–23%` historical overlap, and inter-seed random split overlap). Thus, Breast Cancer `p`-values and bootstrap CIs represent **split-resampling sensitivity** across partition seeds rather than i.i.d. population $p$-values.
3. **No Equivalence or Non-Inferiority Claim Without Margin $\Delta_{\mathrm{NI}}$:** Non-significant `p_holm` (`0.5234` on BC `p=0.05`, `1.0000` on Circles `p=0.05`) reflects **lack of detected difference at $n=10$**, NOT formal statistical equivalence or non-inferiority. Notice also at intermediate Breast Cancer noise (`p=0.010, 0.020`), `objective_adaptive` trails `FixedDRQ_L4` by `-0.0270` / `-0.0268` Macro F1 (`raw p = 0.0137`, `p_holm = 0.0820`), whereas at `p=0.050` on Two Moons, fixed resource penalties induce a **statistically significant degradation** (`-0.0653`, `p_holm = 0.0234`).
