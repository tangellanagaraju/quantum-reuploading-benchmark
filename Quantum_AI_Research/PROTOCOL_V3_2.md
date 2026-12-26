# Final Protocol v3.2 — Scientific Validation Specification

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Protocol Version:** `3.2-scientific-validation` ([configs/protocol_v3_2.yaml](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/configs/protocol_v3_2.yaml))  
**Prior Frozen Artifacts Preserved Untouched:** `results_v3_1/`, [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json), [configs/revised_protocol_v3_1.yaml](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/configs/revised_protocol_v3_1.yaml)  
**Held-Out Test Policy:** **STRICTLY LOCKED (`test_split_access = LOCKED_UNTIL_USER_APPROVAL`)**

---

## 1. Benchmark Suite & Historical Exposure Governance

| Dataset | Regime & Scientific Role in `v3.2` | Provenance & License | Dimensions & `60/20/20` Splits | Historical Exposure & Duplicate Controls |
|---|---|---|---|---|
| **Two Moons (`moons`)** | **Primary Confirmatory Synthetic** (`n=10` independent draws) | `sklearn.datasets.make_moons(n=200, noise=0.15, random_state=seed)`, BSD-3-Clause | `N=200`, $d=2 \to n_q=2$, `120 / 40 / 40` | `0 / 200` overlap with Phase 4 across all 10 seeds (`DATASET_SPLIT_OVERLAP_MATRIX.csv`). |
| **Concentric Circles (`circles`)** | **Primary Confirmatory Synthetic** (`n=10` independent draws) | `sklearn.datasets.make_circles(n=200, noise=0.10, factor=0.5, random_state=seed)`, BSD-3-Clause | `N=200`, $d=2 \to n_q=2$, `120 / 40 / 40` | `0 / 60` Phase 4 test overlap across ALL 10 seeds (`0` val/test; `1` incidental non-test coordinate match at `seed=42` `train` index 70 vs Phase 4 non-test index 11). |
| **UCI Banknote Authentication (`banknote_authentication`)** | **Primary Untouched Real-World Tabular Benchmark** *(Repeated-Holdout Fixed Corpus)* | [UCI ML Repository ID 267](https://archive.ics.uci.edu/dataset/267/banknote+authentication), Creator: Volker Lohweg (2012), **CC BY 4.0**; raw SHA-256 `d0539aae...ce425cb9` ([src/datasets/banknote_v3_2.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/datasets/banknote_v3_2.py)) | Raw `1,372` -> **`1,348` deduplicated** (`738` class `0`, `610` class `1`), `4` wavelet features -> **$n_q=4$ directly (zero PCA)**, `808 / 270 / 270` | **ZERO historical exposure** across Phases 1–13E; all `24` exact duplicate rows removed **prior** to stratified partitioning (`0` cross-split feature duplicates verified). |
| **Breast Cancer Wisconsin (`breast_cancer`)** | **Exploratory Historical Fixed-Corpus Benchmark** | `sklearn.datasets.load_breast_cancer`, CC BY 4.0 | `N=569`, $d=30 \xrightarrow{\text{PCA}} n_q=4$, `341 / 114 / 114` | **Explicit Disclosure:** Phase 4 (`seed=42`) touched `114` test rows; canonical `v3_1` `seed=42` overlaps **`50 / 114` (`43.86%`)** in `test` and **`64 / 114` (`56.14%`)** in `val`; the remaining `9` seeds distribute all `114` exposed rows across `train` (`64–79`), `val` (`19–28`), and `test` (`13–25`, `11.40%–21.93%`). Retained strictly for exploratory sensitivity/transparency, never as an uncontaminated test claim. |

---

## 2. Policy Restructuring & Bell-Probe Separation (Item 4)

- **Removed from Primary Comparative Tables:** `estimated_noise_adaptive` is **excluded** in Protocol `v3.2` because [NOISE_ESTIMATION_POLICY_AUDIT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/NOISE_ESTIMATION_POLICY_AUDIT.md) proved `objective_adaptive` never consumes `p_eff` inside $J(a; \rho_p)$, yielding `450 / 450` (`100%`) identical selections.
- **Retained Primary Policies (`11` distinct comparators):** `FixedDRQ_L1`, `FixedDRQ_L2`, `FixedDRQ_L4`, `FixedDRQ_L6`, `NonEntanglingDRQ_Best`, `global_best_fixed`, `noise_unaware`, `rule_based`, `budget_constrained_val`, `unconstrained_val_tuned`, and `objective_adaptive` (`NA-ADR-HQNN`).
- **Separate Exploratory Bell-Probe Analysis:** `bell_state_zz_probe` + `estimated_rule_based` vs `rule_based` (`0/90` match under pure phase damping, `p_est=0.0000`) remain strictly as an isolated diagnostic showing single-basis $ZZ$ parity channel non-identifiability.

---

## 3. Upgraded Fold-Local Classical Baselines (`src/classical_models/v3_2_pipelines.py`)

All `7` classical comparators (`DummyMajority`, `LogisticRegression`, `SVM_RBF`, `Tuned_RFF`, `RandomForest`, `CompactMLP`, `StandardMLP`) execute inside `sklearn.pipeline.Pipeline`:
1. **Strict Fold-Local Preprocessing:** Every inner `StratifiedKFold(n_splits=5)` CV fold fits `StandardScaler -> [PCA(4) if d > n_q] -> MinMaxScaler((0, pi))` exclusively on fold training indices, eliminating the outer-split scaling leakage present in `v3_1` `Tuned_RFF`.
2. **Comparable Tuning Budgets:** `LogisticRegression`, `SVM_RBF`, `Tuned_RFF` (`RBFSampler(50)+LogReg`), and `RandomForest` each receive an identical **`20`-trial Optuna TPE search $\times$ `5`-fold StratifiedKFold CV** inside `X_train` (`100` CV model fits each), while `CompactMLP` (`hidden=(6,)`) and `StandardMLP` (`hidden=(32,)`) evaluate fixed architectural capacity budgets.

---

## 4. Revised Statistical Protocol (Exploratory vs. Confirmatory & Repeated-Holdout Correction)

1. **Primary Confirmatory Regime (`moons`, `circles` — Independent Synthetic Seeds, $n=10$):**
   - Zero pooling across depolarizing noise rates (`6` distinct strata).
   - Paired Wilcoxon signed-rank `p_raw`, `2,000`-resample paired bootstrap `95%` CIs, Cohen's $d_z$, rank-biserial $r$, and Holm–Bonferroni `p_holm` across the `6` noise levels. Confirmatory positive/negative claims (such as Two Moons `p=0.050` `-0.0653`, `p_Holm=0.0234`) apply only here.
2. **Repeated-Holdout Fixed-Corpus Regime (`banknote_authentication` [untouched] & `breast_cancer` [exploratory historical]):**
   - Because `10` random `60/20/20` seeds re-partition the same finite corpus ($N=1,348$ for Banknote; $N=569$ for Breast Cancer), cross-seed metrics exhibit training/test overlap correlation ([Nadeau & Bengio, 2003](https://doi.org/10.1023/A:1024068626366)).
   - **Rule:** Standard naive Wilcoxon $p$-values on repeated-holdout partitions are **anti-conservative**. Protocol `v3.2` explicitly applies the **Nadeau–Bengio corrected resampled $t$-variance scaling**,
     $$\widehat{\mathrm{Var}}_{\mathrm{NB}}(\bar{d}) = \left(\frac{1}{K} + \frac{n_{\mathrm{eval}}}{n_{\mathrm{train}}}\right) s_d^2, \qquad K=10,\;\frac{n_{\mathrm{eval}}}{n_{\mathrm{train}}} \approx \frac{0.20}{0.60} = \frac{1}{3},$$
     and classifies multi-seed uncertainty intervals on fixed corpora strictly as **partition-sensitivity CIs** rather than i.i.d. population $p$-values (`banknote_authentication` = primary untouched real-tabular sensitivity; `breast_cancer` = exploratory historical comparison).
3. **No Pre-Specified Non-Inferiority Margin:** Absence of statistical rejection at $n=10$ is never framed as equivalence or non-inferiority.

---

## 5. Computational Overhead Corrections & Hardware Simulation Disclosure

- **Corrected Telemetry (`results_v3_2/tables/tab11_computational_overhead_v3_2.csv`, `tab11_interrupted_timing_audit_v3_2.csv`, & `fig15_computational_overhead_analysis_v3_2`):** Isolates `n=4` clean active-CPU Breast Cancer seeds (`969.40 ± 218.64s`, median `908.19s`) from `n=3` sleep-dilated outlier shards (`5,777.90s` mean; `L6_linear = 4,686–4,770s`) and `n=3` partial zero-timer shards (`28` weights at `t=0.0s`), replacing `v3_1` `fig15`'s inflated `2,235.25s` mean.
- **Physical Hardware Exclusion:** Live IBM Quantum hardware execution is explicitly **excluded**; Qiskit Aer density-matrix runs strictly represent *hardware-inspired open-system simulation under assumed representative transmon parameters* (`T1=50us, T2=70us, p_1q=0.0005, p_cx=0.010, shots=1024`).
