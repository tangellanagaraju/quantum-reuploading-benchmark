# Final Statistical Analysis Report (`v3_1` Validation Scope, `n=10`)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Audit Date:** 2026-12-02  
**Primary Statistical Datasets:**  
- [results_v3_1/statistics/full_descriptive_stats_v3_1.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_1/statistics/full_descriptive_stats_v3_1.csv)  
- [results_v3_1/statistics/full_statistical_analysis_v3_1.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_1/statistics/full_statistical_analysis_v3_1.csv) (`144` rows)  
- Independent Recomputation Audit: [INDEPENDENT_STATISTICAL_VERIFICATION.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/INDEPENDENT_STATISTICAL_VERIFICATION.md) (`max_delta <= 1.7347e-17`)  
**Held-Out Test Partition:** **LOCKED (`test_split_accessed = False`)**

---

## 1. Experimental Statistical Design & Integrity Rules

1. **No Noise-Rate Pooling:** Each dataset $\times$ depolarizing noise rate $p \in \{0.000, 0.001, 0.005, 0.010, 0.020, 0.050\}$ is analyzed independently with $n=10$ seed-matched pairs (`42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512`).
2. **Uncertainty & Nonparametric Inference:** Paired differences (`policy - FixedDRQ_L4`), `2,000`-resample paired bootstrap `95%` confidence intervals (`seed=42`), paired Cohen's $d_z$, rank-biserial correlation $r$, exact two-sided Wilcoxon signed-rank `p_raw`, Holm–Bonferroni `p_holm`, and Benjamini–Hochberg `p_fdr_bh` across the 6 noise rates per `(dataset, policy)`.
3. **Strict Regime Separation:**
   - **`moons` & `circles` (`independent_synthetic_realizations`):** Independent synthetic draws per seed ($n=10$).
   - **`breast_cancer` (`repeated_holdout_dependent`):** All 10 seeds re-partition the same $N=569$ observations (and Phase 4 `seed=42` overlaps `13–25` test observations per seed). Per [Nadeau & Bengio (2003)](https://doi.org/10.1023/A:1024068626366), $p$-values and bootstrap CIs reflect **split-resampling sensitivity**, NOT i.i.d. population significance.
4. **Prohibition of Unfounded Non-Inferiority Claims:** No pre-specified non-inferiority margin $\Delta_{\mathrm{NI}}$ exists; non-significant `p_holm` indicates unrejected equality at $n=10$, NOT statistical equivalence.

---

## 2. Primary Results: `objective_adaptive` (NA-ADR-HQNN) vs. `FixedDRQ_L4`

| Dataset (Regime) | Noise $p$ | `objective_adaptive` F1 | `FixedDRQ_L4` F1 | Paired $\Delta\mathrm{F1}$ (`95%` Bootstrap CI) | CNOTs Saved | Cohen's $d_z$ | $p_{\mathrm{raw}}$ | $p_{\mathrm{Holm}}$ |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **Breast Cancer** *(Repeated-Holdout)* | `0.000` | `0.9238` | `0.9398` | `-0.0160` `[-0.0359, +0.0022]` | `90.0%` | `-0.507` | `0.1602` | `0.5234` |
| **Breast Cancer** *(Repeated-Holdout)* | `0.001` | `0.9238` | `0.9408` | `-0.0169` `[-0.0359, +0.0001]` | `90.0%` | `-0.566` | `0.1309` | `0.5234` |
| **Breast Cancer** *(Repeated-Holdout)* | `0.005` | `0.9230` | `0.9397` | `-0.0167` `[-0.0368, +0.0012]` | `95.0%` | `-0.532` | `0.1602` | `0.5234` |
| **Breast Cancer** *(Repeated-Holdout)* | `0.010` | `0.9145` | `0.9416` | `-0.0270` `[-0.0432, -0.0122]` | `100.0%` | `-1.065` | `0.0137` | `0.0820` |
| **Breast Cancer** *(Repeated-Holdout)* | `0.020` | `0.9145` | `0.9413` | `-0.0268` `[-0.0426, -0.0121]` | `100.0%` | `-1.105` | `0.0137` | `0.0820` |
| **Breast Cancer** *(Repeated-Holdout)* | `0.050` | `0.9126` | `0.9208` | `-0.0083` `[-0.0263, +0.0115]` | **`100.0%`** | `-0.259` | `0.3223` | `0.5234` |
| **Circles** *(Independent)* | `0.000` | `0.9925` | `0.9850` | `+0.0075` `[+0.0000, +0.0175]` | `-20.0%` | `+0.445` | `0.5000` | `1.0000` |
| **Circles** *(Independent)* | `0.001` | `0.9925` | `0.9850` | `+0.0075` `[+0.0000, +0.0175]` | `-20.0%` | `+0.445` | `0.5000` | `1.0000` |
| **Circles** *(Independent)* | `0.005` | `0.9850` | `0.9850` | `-0.0000` `[-0.0100, +0.0100]` | `30.0%` | `-0.000` | `0.7500` | `1.0000` |
| **Circles** *(Independent)* | `0.010` | `0.9850` | `0.9850` | `-0.0000` `[-0.0100, +0.0100]` | `45.0%` | `-0.000` | `0.7500` | `1.0000` |
| **Circles** *(Independent)* | `0.020` | `0.9875` | `0.9850` | `+0.0025` `[-0.0075, +0.0125]` | `75.0%` | `+0.135` | `1.0000` | `1.0000` |
| **Circles** *(Independent)* | `0.050` | `0.9850` | `0.9875` | `-0.0025` `[-0.0150, +0.0100]` | **`100.0%`** | `-0.114` | `0.6250` | `1.0000` |
| **Two Moons** *(Independent)* | `0.000` | `0.9850` | `0.9850` | `+0.0000` `[-0.0075, +0.0075]` | `15.0%` | `+0.000` | `1.0000` | `1.0000` |
| **Two Moons** *(Independent)* | `0.001` | `0.9850` | `0.9825` | `+0.0025` `[-0.0050, +0.0125]` | `20.0%` | `+0.176` | `1.0000` | `1.0000` |
| **Two Moons** *(Independent)* | `0.005` | `0.9850` | `0.9825` | `+0.0025` `[-0.0100, +0.0175]` | `35.0%` | `+0.114` | `1.0000` | `1.0000` |
| **Two Moons** *(Independent)* | `0.010` | `0.9800` | `0.9825` | `-0.0025` `[-0.0175, +0.0150]` | `40.0%` | `-0.091` | `1.0000` | `1.0000` |
| **Two Moons** *(Independent)* | `0.020` | `0.9650` | `0.9825` | `-0.0175` `[-0.0375, +0.0051]` | `70.0%` | `-0.492` | `0.1953` | `0.9766` |
| **Two Moons** *(Independent)* | **`0.050`** | **`0.9172`** | **`0.9825`** | **`-0.0653` `[-0.0881, -0.0426]`** | `100.0%` | **`-1.716`** | **`0.0039`** | **`0.0234`** |

---

## 3. Additional Verified Comparisons (`p=0.050`) & Ablations

- **`objective_adaptive` vs. Heuristic `rule_based` (`p=0.050`):**
  - `breast_cancer`: `0.9126` vs `0.8810` (`+0.0316`, `95% CI [+0.0201, +0.0441]`, `p_raw = 0.001953`, **`p_holm = 0.011719`**).
  - `moons`: `0.9172` vs `0.8170` (`+0.1002`, `95% CI [+0.0522, +0.1458]`, `p_raw = 0.003906`, **`p_holm = 0.023438`**).
  - `circles`: `0.9850` vs `0.9622` (`+0.0228`, `95% CI [-0.0072, +0.0533]`, `p_raw = 0.3125`, `p_holm = 1.0000`).
- **Penalty Ablation Recovery (`moons`, `p=0.050`):** Removing resource penalties (`ablation_no_resource_penalties`: `lambda_g=0, lambda_d=0`) increases validation Macro F1 from `0.9172` (`0.0` CNOTs) back to **`0.9725`** (`1.2` mean CNOTs, depth `8.4`), proving the Two Moons degradation stems directly from fixed gate/depth penalties over-pruning entanglement at high `p`.
- **Multi-Channel Bell-Probe Degradation (`phase_damping`, `p=0.050`):** `estimated_rule_based` matches `rule_based` in **`0 / 90`** phase-damping selections (`p_est = 0.0000`) because single-basis $ZZ$ parity commutes with pure dephasing. Notice `objective_adaptive` vs `estimated_noise_adaptive` are identical (`450 / 450`) across all channels and noise rates.
- **Classical Baseline Context (`Reduced_Features`):** `Tuned_RFF` (`0.9583` BC, `0.9900` Circles, `0.9800` Moons) and untuned `SVM_RBF` (`0.9601` BC, `0.9900` Circles, `0.9624` Moons — `0.9824` when Pipeline-tuned) match or outperform compact QNNs across clean conditions (`H2` confirmed).
