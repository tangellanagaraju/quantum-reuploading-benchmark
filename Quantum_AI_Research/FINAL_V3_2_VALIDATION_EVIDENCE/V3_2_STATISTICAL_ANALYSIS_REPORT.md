# Protocol v3.2 Statistical Analysis Report (`V3_2_STATISTICAL_ANALYSIS_REPORT.md`)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-03  
**Independent Verification Status:** **168 / 168 statistical rows cross-checked (`max_delta = 2.220e-16`)**

---

## 1. Statistical Inference Regimes Across the Four Benchmarks

Protocol `v3.2` separates every paired policy inference strictly into three methodological regimes ([v3_2_statistical_analysis.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/statistics/v3_2_statistical_analysis.csv), [tab10_v3_2_statistical_analysis.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/tables/tab10_v3_2_statistical_analysis.csv)):

1. **Confirmatory Independent Synthetic Benchmarks (`moons`, `circles`):**
   - `0 / 60` test overlap (`seed`-indexed independent draws); standard variance factor (`nb_variance_factor = 1/10 = 0.1000`).
2. **Untouched Fixed-Corpus Repeated-Holdout Benchmark (`banknote_authentication`):**
   - Zero historical Phase 4/project exposure (`N = 1,348` deduplicated rows; `808 train / 270 val`, `n_val / n_train = 0.3342`), applying **Nadeau–Bengio corrected variance** (`nb_variance_factor = 1/10 + 270/808 = 0.4342`) with `df = 9` alongside paired Wilcoxon signed-rank tests (`n = 10`) and Holm–Bonferroni multiplicity adjustment across the `6` depolarizing noise rates.
3. **Exploratory Historical Fixed-Corpus Benchmark (`breast_cancer`):**
   - Disclosed historical Phase 4 overlap (`N = 569`; `seed=42` has `50/114 = 43.86%` exposed Phase 4 test rows in `v3_1_test`, `64/114` in `v3_1_val`; remaining `9` seeds contain `13–25/114 = 11.40%–21.93%` in `v3_1_test`; Nadeau–Bengio variance factor `1/10 + 114/341 = 0.4343`). Interpreted strictly as exploratory.

---

## 2. Primary Paired Comparisons: `objective_adaptive` vs. `FixedDRQ_L4`

| Dataset & Regime | `p` | `oa` Mean F1 | `FixedDRQ_L4` F1 | Mean $\Delta$ F1 | 95% Bootstrap CI | Mean CX Saved (%) | Cohen's $d_z$ | Wilcoxon $p_{\text{Holm}}$ | Nadeau–Bengio $p_{\text{Holm}}$ |
|---|---|---|---|---|---|---|---|---|---|
| `banknote` *(Untouched NB)* | `0.000` | `0.9884` | `0.9944` | `-0.0060` | `[-0.0119, -0.0015]` | `+30.0%` | `-0.640` | `0.0625` | `0.6280` |
| `banknote` *(Untouched NB)* | `0.001` | `0.9754` | `0.9944` | `-0.0190` | `[-0.0361, -0.0075]` | `+50.0%` | `-0.775` | `0.0234` | `0.6280` |
| `banknote` *(Untouched NB)* | `0.005` | `0.9694` | `0.9944` | `-0.0250` | `[-0.0436, -0.0097]` | `+60.0%` | `-0.891` | `0.0156` | `0.6280` |
| `banknote` *(Untouched NB)* | **`0.010`** | **`0.9094`** | **`0.9940`** | **`-0.0846`** | **`[-0.0913, -0.0775]`** | **`+100.0%`** | **`-7.009`** | **`0.0117`** | **`1.28e-05`** |
| `banknote` *(Untouched NB)* | **`0.020`** | **`0.9109`** | **`0.9933`** | **`-0.0824`** | **`[-0.0894, -0.0753]`** | **`+100.0%`** | **`-6.518`** | **`0.0117`** | **`1.96e-05`** |
| `banknote` *(Untouched NB)* | `0.050` | `0.9151` | `0.9746` | `-0.0595` | `[-0.0821, -0.0293]` | `+100.0%` | `-1.292` | `0.0273` | `0.3262` |
| `moons` *(Confirmatory)* | `0.020` | `0.9650` | `0.9825` | `-0.0175` | `[-0.0375, +0.0051]` | `+70.0%` | `-0.492` | `0.9766` | `0.7697` |
| `moons` *(Confirmatory)* | **`0.050`** | **`0.9172`** | **`0.9825`** | **`-0.0653`** | **`[-0.0881, -0.0426]`** | **`+100.0%`** | **`-1.716`** | **`0.0234`** | **`0.0025`** |
| `circles` *(Confirmatory)* | `0.050` | `0.9850` | `0.9875` | `-0.0025` | `[-0.0150, +0.0100]` | `+100.0%` | `-0.114` | `1.0000` | `1.0000` |
| `breast_cancer` *(Exploratory)* | `0.050` | `0.9126` | `0.9208` | `-0.0083` | `[-0.0263, +0.0115]` | `+100.0%` | `-0.259` | `0.5234` | `1.0000` |

**Interpretation Guidance:**
- On **Banknote (`p=0.010, 0.020`)** and **Two Moons (`p=0.050`)**, fixed penalty over-pruning causes **statistically significant validation Macro F1 losses** even under strict Holm–Bonferroni and Nadeau–Bengio corrections (`p_NB_Holm <= 0.0025`).
- On **Circles (`p=0.050`)** and **Breast Cancer (`p=0.050`)**, non-significant `p` values (`p_Holm >= 0.52`) reflect small observed differences (`-0.0025`, `-0.0083`) and low `n=10` power — **they must NOT be misstated as formal non-inferiority or statistical equivalence proof**.

---

## 3. Secondary Comparison: `objective_adaptive` vs. Heuristic `rule_based`

Source: [v3_2_stat_vs_rule_based.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/statistics/v3_2_stat_vs_rule_based.csv) and [tab10b_v3_2_oa_vs_rule_based.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/tables/tab10b_v3_2_oa_vs_rule_based.csv).

- **`banknote_authentication` (`p=0.050`):** `objective_adaptive` outperforms `rule_based` by **`+0.0756` (`0.9151` vs `0.8395`, CI `[+0.0620, +0.0900]`, Wilcoxon $p_{\text{Holm}}=0.0117$, Nadeau–Bengio $p_{\text{Holm}}=0.0043$)**; conversely at **`p=0.010`**, `rule_based` preserves `L2_linear` (`0.9810`) while `objective_adaptive` collapses to `L2_none` (`0.9094`, **`-0.0715`**, NB $p_{\text{Holm}}=1.23\times 10^{-4}$).
- **`moons` (`p=0.050`):** `objective_adaptive` outperforms `rule_based` by **`+0.1002` (`0.9172` vs `0.8170`, CI `[+0.0522, +0.1458]`, Wilcoxon $p_{\text{Holm}}=0.0234$, NB $p_{\text{Holm}}=0.0214$)**.
- **`breast_cancer` (`p=0.050`):** `objective_adaptive` improves over `rule_based` by **`+0.0316` (`0.9126` vs `0.8810`, CI `[+0.0201, +0.0441]`, Wilcoxon $p_{\text{Holm}}=0.0117$, NB $p_{\text{Holm}}=0.2696$)**.
- **`circles` (`p=0.050`):** `+0.0228` (`0.9850` vs `0.9622`, CI `[-0.0072, +0.0533]`, non-significant).
