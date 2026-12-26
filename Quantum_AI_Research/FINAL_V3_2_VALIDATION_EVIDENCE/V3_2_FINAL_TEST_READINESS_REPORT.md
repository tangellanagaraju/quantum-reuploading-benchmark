# Protocol v3.2 Final Test Readiness & Approval Gate (`V3_2_FINAL_TEST_READINESS_REPORT.md`)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Updated Date:** 2026-12-03  
**Held-Out Test Partition Policy:** **LOCKED (`test_split_access = LOCKED_UNTIL_USER_APPROVAL`, `test_split_accessed = false`)**

---

## 1. Completed Protocol v3.2 Validation State (Stages A–D Complete)

- **Stage A Complete (`350` Rows):** Fold-local `sklearn.pipeline.Pipeline` classical baselines executed across all `4` datasets (`banknote_authentication`, `breast_cancer` Full+Reduced, `moons`, `circles`) $\times$ `10` seeds ([v3_2_classical_baselines.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/v3_2_classical_baselines.csv)). Zero outer preprocessing leakage; comparable `20 x 5-fold` Optuna budgets.
- **Stage B Complete (`120` New Checkpoints / `480` Total Frozen Checkpoints):** Trained all `120` fresh 4-qubit Banknote Authentication checkpoints (`depths [1, 2, 4, 6]`, `10` seeds $\times$ `12` architectures), digested in [V3_2_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/V3_2_MODEL_MANIFEST.json), while preserving all `360 / 360` `v3_1` checkpoints and `19 / 19` critical file hashes in [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json) (`0` mismatches).
- **Stage C Complete:** Banknote candidate grid (`720` rows), non-redundant policy comparison excluding duplicate `estimated_noise_adaptive` (`660` rows), penalty/constraint ablations (`420` rows), and extra noise channels retaining Bell-probe `estimated_rule_based` (`540` rows) completed cleanly.
- **Stage D Complete & Verified:**
  - `10`-seed Banknote Qiskit Aer hardware-inspired simulation (`30` rows, `270` val samples).
  - Independent observation-level verification of `194,400` Banknote predictions (`max_abs_discrepancy = 0.000e+00`) and `12` canonical ASAP DAG resource profiles (`0` mismatches).
  - Independent statistical cross-check across `168` rows (`max_delta = 2.220e-16`), separating confirmatory independent synthetic (`moons`, `circles`), untouched fixed-corpus repeated-holdout Nadeau–Bengio (`banknote_authentication`), and exploratory historical repeated-holdout (`breast_cancer`).
  - Regenerated clean active-CPU overhead tables and figures isolating all standby-dilated outlier timers (`fig06`–`fig15` `v3_2`, `33` figure files, `24` table files).
  - Packaged verification evidence bundle: [FINAL_V3_2_VALIDATION_EVIDENCE.zip](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_V3_2_VALIDATION_EVIDENCE.zip).

---

## 2. Pre-Test Disclosure Summary & Approval Gate (Stage E)

| Gate Item | Status | Required Handling if Held-Out Test (`Stage E`) Is Approved |
|---|---|---|
| **V32-GATE-01 (`X_test, y_test` Lock)** | **LOCKED (`test_split_accessed: false`)** | No test observation across any of the `4` datasets has been accessed. One-time Stage E held-out evaluation requires explicit PI authorization. |
| **V32-GATE-02 (Benchmark Classification)** | **VERIFIED** | Treat `moons` (`0` overlap) & `circles` (`0` test overlap; single non-test coordinate `(-0.7059, 0.6037)` resolved) as confirmatory synthetic; `banknote_authentication` (`N=1,348`, `270` test) as untouched real-world repeated-holdout with Nadeau–Bengio correction; and `breast_cancer` (`seed=42: 50/114=43.86%`; non-42 seeds: `13–25/114`) strictly as exploratory historical fixed-corpus. |
| **V32-GATE-03 (Negative Results Retention)** | **VERIFIED** | Disclose without softening: (a) `objective_adaptive` (`lambda_g=0.15, lambda_d=0.10, lambda_r=0.20`) over-prunes essential CNOTs on Banknote (`p=0.01–0.05`, `-0.0846` F1 at `p=0.01`, NB `p_Holm=1.28e-5`) and Two Moons (`p=0.05`, `-0.0653` F1); (b) fold-local `SVM_RBF` (`0.9981` Banknote) and `Tuned_RFF` (`0.9970`) outperform or match all DRQ models; (c) ZZ Bell probing is blind to `phase_damping`. |
| **V32-GATE-04 (Hardware Scope & Authorship)** | **EXCLUDED / USER-OWNED** | No live IBM QPU runs; Aer simulations must be framed strictly as hardware-inspired noise-model evaluations under assumed transmon parameters. Manuscript will be authored manually in Overleaf with ChatGPT. |

---

## 3. Next PI Decision Checkpoint

**Validation (`Stages A–D`) is 100% complete and frozen (`480` total quantum checkpoints). Stage E (`X_test, y_test`) remains strictly LOCKED.**

To proceed, please confirm one of:
1. **Authorize One-Time Stage E Held-Out Test Evaluation (`Banknote`, `Moons`, `Circles`, exploratory `Breast Cancer`):** Evaluate frozen `480` quantum checkpoints + Stage A classical models once on locked `X_test, y_test` under the `v3.2` statistical & disclosure framework (with optional exclusion or separate reporting of unconstrained/less-penalized variants alongside fixed `objective_adaptive`), **or**
2. **Pause at Pre-Test Checkpoint / Tune Controller Penalty Weights Before Any Test Unlock:** Note that any further penalty tuning requires updating validation protocol `v3.3` before unlocking `X_test, y_test`.
