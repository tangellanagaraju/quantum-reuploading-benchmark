# Pre-Test Readiness Gate Report (Phase 13A)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-01  
**Held-Out Test Partition Status:** **LOCKED (`LOCKED_UNTIL_USER_APPROVAL`)**  
**Overall Readiness Status:** **BLOCKED ON TWO APPROVALS** (Code & methodology verified; full 10-seed validation sweep + final held-out test unlock pending explicit PI authorization)

---

## 1. Pre-Test Gate Checklist

| Gate Criterion | Verification Evidence | Gate Status |
|---|---|---|
| 1. Versioned backup of pre-correction v1 files created | `backups/pre_correction_v1/` exists with 9 archived subdirectories | **PASS** |
| 2. Autodiff, gradients, loss, and label sign verified | `tests/test_training_gradients.py` (central finite-diff match `rtol=1e-3, atol=1e-4`, >90% toy overfit, sign alignment) | **PASS** |
| 3. Full automated regression suite passes after final edits | `.venv\Scripts\python.exe -m pytest tests/ -v`: **`244 passed, 1 warning in 105.08s`** (`pytest_full_regression.log`); `ruff check`: `0` errors | **PASS** |
| 4. Zero-leakage preprocessing verified | `tests/test_data_loader.py` (all 5 datasets checked: Scaler & PCA fitted on `X_train` only) | **PASS** |
| 5. True multi-objective controller integration verified | `NoiseAwareController` searches 12 independently trained candidates across 5 policies (`80` pilot decisions logged) | **PASS** |
| 6. Bell probe & hardware-inspired checkpoint parity verified | `pilot_bell_probe_results.csv` (`48` rows) + `pilot_hardware_inspired_results.csv` (`6` matched checkpoint runs) | **PASS** |
| 7. Pilot revalidation verified on Train/Val only (`test_split_accessed: false`) | `results_v2/pilot/logs/pilot_execution_metadata.json` (`1494.11s`, 0 errors) | **PASS** |
| 8. **Full 10-seed, 3-dataset (`breast_cancer`, `moons`, `circles`) Validation Sweep** | Estimated unoptimized wall time: **`186.76 min`** (~3.1 hours) across `6` noise rates & `10` seeds; NOT yet executed | **PENDING USER APPROVAL** |
| 9. **Single-Shot Unlock & Evaluation on Sealed 20% Held-Out Test Split** | `configs/revised_protocol_v3.yaml` -> `test_split_access: LOCKED_UNTIL_USER_APPROVAL`; **0 test evaluations executed** | **LOCKED / BLOCKED** |

---

## 2. Explicit Unlock Sequence Required Before Test Evaluation

1. **Step A (User Authorization Required):** Approve running the full $n=10$ seed $\times$ 3 datasets (`breast_cancer`, `moons`, `circles`) $\times$ 6 noise rates `[0.000, 0.001, 0.005, 0.010, 0.020, 0.050]` validation & policy benchmark writing to `results_v2/full/` (~3.1 hours estimated, or confirm optimization/batching).
2. **Step B (Confirmatory Statistical Audit):** Inspect `results_v2/full/` per-cell ($n=10$) Wilcoxon signed-rank tests, Holm-Bonferroni corrections, and classical baselines. Lock exact hyperparameters and controller budgets without tuning on test data.
3. **Step C (Explicit One-Time Test Unlock):** Only after explicit user authorization to evaluate the held-out test partition, evaluate locked models once on `X_test, y_test` and archive immutable final metrics under `results_v2/test/`.

---

## 3. Integrity Guarantee

During Phase 13A pilot verification:
- `"test_split_accessed": false` in `results_v2/pilot/logs/pilot_execution_metadata.json`.
- Zero hyperparameter, early stopping, or architecture decisions were touched by `X_test` or `y_test`.
