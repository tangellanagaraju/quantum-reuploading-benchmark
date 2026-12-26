# Remaining Scientific Blockers Register (`v3.2` Post-Validation Gate)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-03  
**Test Access State:** **LOCKED (`test_split_access = LOCKED_UNTIL_USER_APPROVAL`, `test_split_accessed = false`)**

---

## 1. Status of Previously Identified Blockers (Phase 13E $\rightarrow$ Protocol `v3.2`)

| Blocker ID | Original Issue | `v3.2` Validation Status | Current Evidence / Handling |
|---|---|---|---|
| **BLK-02 (`breast_cancer` Corpus Overlap + `circles` Match Check)** | Repeated holdouts on `N=569` shared Phase 4 test samples across all 10 seeds (`seed=42: 50/114 = 43.86%`; `123..512: 13–25/114`). | **MITIGATED & RESOLVED IN VALIDATION SCOPE** | Verified zero test overlap (`0/60`) across all 10 `moons`/`circles` seeds (`circles` single coordinate match was non-test index `11` $\rightarrow$ `train` index `70`); added untouched `N=1,348` deduplicated UCI `banknote_authentication` (`120` 4q checkpoints, Nadeau–Bengio corrected); reclassified `breast_cancer` strictly as *exploratory historical fixed-corpus*. |
| **BLK-03 (`estimated_noise_adaptive` Duplication)** | Ignored scalar `p_eff`, duplicating `objective_adaptive` (`450/450`). | **RESOLVED IN `v3.2`** | Removed `estimated_noise_adaptive` from all primary `v3.2` comparisons and unified multi-dataset tables; retained Bell-probe `estimated_rule_based` separately under `tab07_v3_2_noise_channels`. |
| **BLK-04 (Classical Baseline Asymmetry)** | Frozen `v3.1` `SVM_RBF` untuned; `Tuned_RFF` pre-scaled outside CV. | **RESOLVED IN `v3.2`** | Stage A re-executed all classical baselines across all `4` datasets $\times$ `10` seeds using strict fold-local `sklearn.pipeline.Pipeline` + `20 x 5-fold` Optuna CV (`SVM_RBF`, `Tuned_RFF`, `LogisticRegression`, `RandomForest`). |
| **BLK-05 (`fig15` Timing Skew & Legacy Citations)** | Sleep-dilated and zero-timer BC outliers skewed `fig15`; legacy refs broken. | **RESOLVED IN `v3.2`** | `tab11_v3_2_banknote_timing_audit`, `tab11_v3_2_all_datasets_overhead`, and `fig15_v3_2_all_datasets_overhead` isolate standby-dilated outliers (`3` BC shards, `3` Banknote overnight shards) strictly from clean active-CPU medians; [VERIFIED_REFERENCES.bib](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/VERIFIED_REFERENCES.bib) verified. |

---

## 2. Active Blockers Before Publication / Held-Out Test Claims

| Blocker ID | Classification | Exact Finding | Required Action |
|---|---|---|---|
| **BLK-01 (PI Stage E Held-Out Test Approval Gate)** | Governance / Leakage Lock | `X_test, y_test` remain strictly locked across all `4` datasets (`test_split_accessed = false`). Zero held-out test metrics exist yet. | Principal Investigator authorization via [V3_2_FINAL_TEST_READINESS_REPORT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/V3_2_FINAL_TEST_READINESS_REPORT.md) before any Stage E test evaluation. |
| **BLK-06 (No Live Physical QPU Execution)** | Hardware Scope | All hardware evaluations are Qiskit Aer `density_matrix` noise simulations using assumed transmon parameters. | Frame hardware experiments explicitly as *hardware-inspired open-system density-matrix simulation* — never physical QPU validation. |
| **BLK-07 (`objective_adaptive` Over-Pruning on Entanglement-Required Tasks)** | Empirical Negative Finding | On `banknote_authentication` (`p=0.01–0.05`) and `moons` (`p=0.05`), fixed penalty weights (`lambda_g=0.15, lambda_d=0.10, lambda_r=0.20`) prune essential CNOTs (`-0.0846` F1 loss at Banknote `p=0.01`, NB `p_Holm=1.28e-5`; `-0.0653` at Moons `p=0.05`). | Disclose prominently in manuscript and claim matrix; do not retune fixed `v3.2` weights post-hoc without versioning a separate pre-registered validation protocol before Stage E. |
| **BLK-08 (Manual Overleaf Manuscript Authoring)** | Researcher-Owned Deliverable | Paper drafting/submission is manually performed by PI in Overleaf using verified evidence bundles only. | Ground every manuscript table/figure/claim directly in `V3_2_CLAIM_EVIDENCE_MATRIX.csv`, `VERIFIED_REFERENCES.bib`, and `FINAL_V3_2_VALIDATION_EVIDENCE.zip`. |
