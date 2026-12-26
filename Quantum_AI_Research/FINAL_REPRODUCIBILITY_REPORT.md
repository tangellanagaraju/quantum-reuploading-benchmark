# Final Reproducibility & Software Engineering Verification Report (`FINAL_REPRODUCIBILITY_REPORT.md`)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Verification Date:** 2026-12-03  
**Freeze Manifests:** [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json) (`360 v3_1`), [V3_2_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/V3_2_MODEL_MANIFEST.json) (`120 v3_2 Banknote`), [pretest_verification_report.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/pretest_verification_report.json)  
**Stage E Test Status:** **EXECUTED ONCE UNDER FROZEN WEIGHTS (`test_split_accessed = true`)**

---

## 1. Exact Compute Environment & Pinned Versions

- **OS & Hardware:** `Windows-11-10.0.26300-SP0` (`AMD64`), `4` physical cores / `8` logical CPUs, `15.87 GB` usable RAM (`peak Stage E RAM = 12.64 GB`).
- **Parallel Execution Determinism:** `MAX_WORKERS=3` with single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`).
- **Pinned Python Environment (`FINAL_MODEL_MANIFEST.json`):** `python 3.14.10`, `pennylane 0.45.1`, `pennylane-lightning 0.45.0`, `qiskit 2.6.2`, `qiskit-aer 0.18.4`, `torch 2.15.0`, `numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `optuna 5.1.0`, `pytest 9.2.0`, `ruff 0.17.6`.

---

## 2. Cryptographic & Independent Numerical Verification Ledger

| Verification Check | Scope Checked | Result | Primary Evidence |
|---|---|---|---|
| **Pre-Test Quantum Checkpoint Integrity** | `480 / 480` frozen checkpoints (`360 v3_1 + 120 v3_2 Banknote`) SHA-256 | **`480 / 480` match (`0` mismatches)** | [pretest_verification_report.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/pretest_verification_report.json) |
| **Critical File & Partition Integrity** | `19 / 19` code/config SHA-256 + `40` train/val partitions (`30 v3_1 + 10 Banknote`) | **`0` mismatches** | [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json) |
| **Stage A Classical Reproduction** | All `350` Stage A `Pipeline` configurations re-fit before test inference | **`max_delta = 0.000e+00`** on `val_macro_f1` | [stage_e_execution_metadata.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/logs/stage_e_execution_metadata.json) |
| **Stage E Held-Out Prediction Audit** | **`875,660`** individual test predictions across `7,200` Q + `350` C evaluations | **`max_abs_discrepancy = 0.000e+00`** across 12 metrics/confusion counts | [FINAL_TEST_PREDICTIONS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_TEST_PREDICTIONS.csv), [stage_e_independent_metric_verification.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/stage_e_independent_metric_verification.csv) |
| **Stage E Statistical Cross-Check** | All `168` paired rows (mean diff, Wilcoxon, Nadeau–Bengio, Holm) | **`max_delta = 0.000e+00`** | [stage_e_statistical_analysis.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/statistics/stage_e_statistical_analysis.csv) |
| **Canonical Resource Accounting** | `24` (`2q + 4q`) `v3_1` + `12` (`4q` Banknote) vs ASAP DAG & Qiskit/PennyLane specs | **`0` mismatches** | [CIRCUIT_RESOURCE_VERIFICATION.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/CIRCUIT_RESOURCE_VERIFICATION.csv), [v3_2_resource_verification.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/v3_2_resource_verification.csv) |
| **Bibliography Audit** | `55` entries in [VERIFIED_REFERENCES.bib](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/VERIFIED_REFERENCES.bib) | **`55 / 55` unique balanced entries** | [REFERENCE_METADATA_AUDIT.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/REFERENCE_METADATA_AUDIT.csv) |

---

## 3. Exact Reproduction Pipeline Commands

```powershell
# 1. Automated lint & full test suite
.venv\Scripts\ruff.exe check src tests scripts
.venv\Scripts\pytest.exe tests/ -q

# 2. Pre-test cryptographic & validation-decision freeze verification
.venv\Scripts\python.exe scripts/run_stage_e_pretest_verification.py

# 3. Frozen Stage E one-time held-out evaluation
.venv\Scripts\python.exe scripts/run_stage_e_evaluation.py --confirm-run

# 4. Stage E prediction verification, statistics, 16 figures & 14 tables
.venv\Scripts\python.exe scripts/run_stage_e_analysis_and_figures.py
```
