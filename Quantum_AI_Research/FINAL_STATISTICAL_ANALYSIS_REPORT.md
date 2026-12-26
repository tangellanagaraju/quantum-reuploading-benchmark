# Final Statistical Analysis Report — Stage E Held-Out Evaluation (`FINAL_STATISTICAL_ANALYSIS_REPORT.md`)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-03  
**Independent Cross-Check Status:** **168 / 168 statistical rows verified (`max_delta = 0.000e+00`)**  
**Source Data:** [stage_e_statistical_analysis.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/statistics/stage_e_statistical_analysis.csv), [stage_e_stat_vs_rule_based.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/statistics/stage_e_stat_vs_rule_based.csv)

---

## 1. Frozen Three-Regime Statistical Methodology

- **Regime 1 — Confirmatory Independent Synthetic (`moons`, `circles`):** `n = 10` independent synthetic draws (`0/60` overlap; variance factor `0.1000`, `df = 9`).
- **Regime 2 — Untouched Fixed-Corpus Repeated Holdout (`banknote_authentication`):** Zero historical exposure; repeated 60/20/20 partitions (`808 / 270 / 270`, `n_test/n_train = 0.3342`) analyzed with **Nadeau–Bengio corrected paired t-tests** (`nb_variance_factor = 0.4342`, `df = 9`) alongside `10,000`-resample paired bootstrap 95% CIs, Cohen's $d_z$, Wilcoxon signed-rank tests, and Holm–Bonferroni multiplicity adjustment per `(dataset, policy)` across the `6` noise rates (no pooling across dependent noise rates).
- **Regime 3 — Exploratory Historical Fixed-Corpus (`breast_cancer`):** Overlapping repeated holdouts over `N = 569` (`seed=42: 50/114 = 43.86%`; non-`42`: `13–25/114 = 11.40%–21.93%`; Nadeau–Bengio factor `0.4343`). Interpreted strictly as exploratory.
- **No Non-Inferiority Overclaiming:** Non-significant $p$-values never assert formal statistical equivalence without a pre-specified margin.

---

## 2. Primary Paired Comparisons on Held-Out Test: `objective_adaptive` vs. `FixedDRQ_L4`

| Dataset & Regime | `p` | `oa` Mean F1 | `FixedDRQ_L4` F1 | $\Delta$ F1 | 95% Bootstrap CI | CX Saved (%) | Wilcoxon $p_{\text{Holm}}$ | Nadeau–Bengio $p_{\text{Holm}}$ |
|---|---|---|---|---|---|---|---|---|
| `banknote` *(Untouched NB)* | `0.000` | `0.9813` | `0.9903` | `-0.0090` | `[-0.0149, -0.0034]` | `+30.0%` | `0.0313` | `0.3366` |
| `banknote` *(Untouched NB)* | `0.001` | `0.9667` | `0.9903` | `-0.0236` | `[-0.0386, -0.0112]` | `+50.0%` | `0.0117` | `0.3366` |
| `banknote` *(Untouched NB)* | `0.005` | `0.9611` | `0.9899` | `-0.0288` | `[-0.0427, -0.0164]` | `+60.0%` | `0.0117` | `0.3273` |
| **`banknote` *(Untouched NB)*** | **`0.010`** | **`0.9074`** | **`0.9899`** | **`-0.0825`** | **`[-0.0989, -0.0681]`** | **`+100.0%`** | **`0.0117`** | **`0.0052`** |
| **`banknote` *(Untouched NB)*** | **`0.020`** | **`0.9067`** | **`0.9892`** | **`-0.0825`** | **`[-0.0977, -0.0694]`** | **`+100.0%`** | **`0.0117`** | **`0.0035`** |
| `banknote` *(Untouched NB)* | `0.050` | `0.9110` | `0.9747` | `-0.0637` | `[-0.0902, -0.0319]` | `+100.0%` | `0.0273` | `0.3273` |
| **`moons` *(Confirmatory)*** | **`0.050`** | **`0.9023`** | **`0.9775`** | **`-0.0752`** | **`[-0.1177, -0.0401]`** | **`+100.0%`** | **`0.0234`** | **`0.0366`** |
| `moons` *(Confirmatory)* | `0.020` | `0.9299` | `0.9775` | `-0.0476` | `[-0.1051, +0.0000]` | `+70.0%` | `0.9375` | `0.6338` |
| `moons` *(Confirmatory)* | `0.000` | `0.9850` | `0.9775` | `+0.0075` | `[+0.0000, +0.0225]` | `+15.0%` | `1.0000` | `1.0000` |
| `circles` *(Confirmatory)* | `0.050` | `0.9750` | `0.9700` | `+0.0050` | `[-0.0050, +0.0175]` | `+100.0%` | `1.0000` | `1.0000` |
| `breast_cancer` *(Exploratory)* | `0.050` | `0.9139` | `0.9083` | `+0.0055` | `[-0.0212, +0.0355]` | `+100.0%` | `1.0000` | `1.0000` |

---

## 3. Secondary Comparisons Reported Separately (`budget_constrained_val` & `rule_based`)

1. **Unconstrained Validation Selection (`budget_constrained_val` vs. `FixedDRQ_L4`):**
   - Avoids intermediate over-pruning on **Banknote** at `p=0.010` (`0.9888` vs `0.9899`, $\Delta=-0.0011$, NB $p_{\text{Holm}}=1.00$) and `p=0.020` (`0.9884` vs `0.9892`, $\Delta=-0.0008$, NB $p_{\text{Holm}}=1.00$), and mitigates **Moons** `p=0.050` degradation (`0.9324` vs `0.9775`, $\Delta=-0.0451$, NB $p_{\text{Holm}}=0.8787$, saving `70%` CNOTs).
2. **`objective_adaptive` vs. Heuristic `rule_based` (`tab10b_final_oa_vs_rule_based.csv`):**
   - **Banknote (`p=0.050`):** `+0.0725` (`0.9110` vs `0.8385`, CI `[+0.0626, +0.0813]`, Wilcoxon $p_{\text{Holm}}=0.0117$, **NB $p_{\text{Holm}}=0.00042$**). Conversely at **`p=0.010`**, `rule_based` preserves `L2_linear` (`0.9750`) over over-pruned `objective_adaptive` (`0.9074`, `-0.0675`, NB $p_{\text{Holm}}=0.0107$).
   - **Moons (`p=0.050`):** **`+0.1161`** (`0.9023` vs `0.7861`, CI `[+0.0687, +0.1686]`, Wilcoxon $p_{\text{Holm}}=0.0234$, **NB $p_{\text{Holm}}=0.0139$**).
   - **Circles (`p=0.050`):** `+0.0361` (`0.9750` vs `0.9388`, CI `[-0.0049, +0.0847]`, $p_{\text{Holm}}=0.9609$).
   - **Breast Cancer (`p=0.050`, Exploratory):** `+0.0512` (`0.9139` vs `0.8627`, CI `[+0.0357, +0.0674]`, Wilcoxon $p_{\text{Holm}}=0.0117$, NB $p_{\text{Holm}}=0.1069$).
