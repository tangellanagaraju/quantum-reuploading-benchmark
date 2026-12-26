# Stage E Final Held-Out Test Completion Report (`STAGE_E_COMPLETION_REPORT.md`)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Authorization:** Researcher Explicit Authorization Option 1 (One-Time Stage E Held-Out Test Evaluation under Frozen Protocol `v3.2`)  
**Completion Date:** 2026-12-03  
**Physical IBM Quantum Execution:** **EXCLUDED** (Qiskit Aer open-system density-matrix simulation only)

---

## 1. Pre-Execution Integrity Gate & Freeze Verification

Prior to reading any `X_test, y_test` observation across any dataset, [run_stage_e_pretest_verification.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/scripts/run_stage_e_pretest_verification.py) passed **100%** of integrity checks ([pretest_verification_report.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/pretest_verification_report.json)):

- **Frozen Quantum Checkpoints (`480 / 480` Verified, `0` Mismatches):** `360` preserved `results_v3_1/checkpoints/*.npz` (`FINAL_MODEL_MANIFEST.json`) + `120` fresh `results_v3_2/checkpoints/*.npz` (`V3_2_MODEL_MANIFEST.json`) Banknote 4-qubit models.
- **Critical Source & Config Files (`19 / 19` Verified, `0` Mismatches):** Exact SHA-256 parity prior to test unlock.
- **Dataset Partitions (`40 / 40` Verified):** All `30` `v3_1` train+val SHA-256 digests (`breast_cancer`, `moons`, `circles`) and `10` deduplicated UCI `banknote_authentication` (`1,348` unique rows, `808 / 270 / 270`, zero cross-split leakage).
- **Stage A Classical Configs (`350 / 350` Valid):** Valid Optuna `best_params` across fold-local `Pipeline` baselines; bit-level validation reproduction verified during Stage E (`max_delta = 0.000e+00`).
- **Frozen Penalty Weights & Validation-Only Selections:** Retained $(\lambda_g=0.15, \lambda_d=0.10, \lambda_r=0.20)$ unchanged; froze all `2,640` depolarizing policy decisions, `2,160` extra-channel decisions, and `1,680` ablation decisions strictly from validation logs before test access.

---

## 2. Executed Stage E Scope & Outputs

From [stage_e_execution_metadata.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/logs/stage_e_execution_metadata.json):

- **Total Execution Wall Time:** `66.72 min` (`4,002.98s`, `workers = 3`, peak RAM = `12.64 GB`).
- **Evaluated Models:**
  - `350` Stage A classical `Pipeline` baselines (`FINAL_CLASSICAL_BASELINE_RESULTS.csv`) across `4` datasets $\times$ `10` seeds (`Full` + `Reduced` on `breast_cancer`).
  - `480` frozen quantum candidate models across `6` depolarizing rates + `9` extra-channel conditions (`7,200` candidate evaluations in `stage_e_candidate_test_results.csv`, `2,640` policy rows, `2,160` extra-channel rows, `1,680` ablation rows).
  - `60` Qiskit Aer hardware-inspired open-system test evaluations (`10` seeds $\times$ `3` circuits across Banknote `270` and Breast Cancer `114` test samples).
- **Prediction Records & Verification:**
  - Saved **`875,660`** observation-level test predictions in [FINAL_TEST_PREDICTIONS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_TEST_PREDICTIONS.csv).
  - Independent recomputation across all `7,200` quantum candidate and `350` classical evaluations yielded **`max_abs_discrepancy = 0.000e+00`** across Accuracy, Balanced Accuracy, Macro Precision/Recall/F1, MCC, ROC-AUC, Classification Loss, and `tn/fp/fn/tp` confusion counts ([stage_e_independent_metric_verification.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/stage_e_independent_metric_verification.csv)).
  - Independent recomputation of all `168` paired statistical rows yielded **`max_delta = 0.000e+00`** ([stage_e_statistical_analysis.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/statistics/stage_e_statistical_analysis.csv)).

---

## 3. Dataset Scientific Regimes Preserved

1. **`banknote_authentication` (`N = 1,348`, `270` held-out test per seed):** Zero historical project exposure; repeated-holdout statistical inference with Nadeau–Bengio variance correction (`df = 9`, factor `0.4342`).
2. **`moons` & `circles` (`N = 200`, `40` held-out test per seed):** Confirmatory independent synthetic realizations (`0/60` historical test overlap).
3. **`breast_cancer` (`N = 569`, `114` held-out test per seed):** Strictly **exploratory historical fixed-corpus repeated-holdout evaluation** (`seed=42` overlaps `50/114 = 43.86%` with historical Phase 4 test; non-`42` seeds overlap `13–25/114 = 11.40%–21.93%`; Nadeau–Bengio factor `0.4343`). Never claimed as an untouched benchmark.
