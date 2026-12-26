# Final Held-Out Test Readiness Report (Phase 13C)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-02  
**Protocol Version:** `3.1-phase13c` ([configs/revised_protocol_v3_1.yaml](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/configs/revised_protocol_v3_1.yaml))  
**Held-Out Test Partition Access:** **LOCKED (`test_split_access: LOCKED_UNTIL_USER_APPROVAL`, `test_split_accessed: false`)**

---

## 1. Zero Test Leakage Verification

- **Audited Execution Logs & Manifest:**
  - `results_v2/pilot/logs/pilot_execution_metadata.json`: `"test_split_accessed": false`
  - `EXPERIMENT_MANIFEST.json`: hashed `X_train` and `X_val` arrays only (`test_split_accessed: false`)
  - `results_v3_1/logs/v3_1_execution_metadata.json`: `"test_split_accessed": false`
- **Legacy v1 Isolation Note:** Legacy broken Phase 8–11 script `scripts/run_final_evaluation.py` remains quarantined inside `backups/pre_correction_v1/` / `scripts/` and was never part of `v2` or `v3_1` data generation; all `v3_1` train/val models (`360` trained checkpoints under `results_v3_1/checkpoints/`) were trained and selected cleanly without ever inspecting held-out `test` features or labels.

---

## 2. Frozen Specification Checklist (Pre-Test Lock State)

| Pipeline Element | Frozen Artifact / Value Ready for One-Time Test Evaluation | Freeze Status |
|---|---|---|
| **Dataset Partitions** | Stratified 60/20/20 splits via `src/datasets/dataset_loader.py` across 10 seeds `[42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512]` (`breast_cancer` 341/114/114, `moons` 120/40/40, `circles` 120/40/40) | **FROZEN** |
| **Preprocessing** | Train-only `StandardScaler`, Train-only `PCA(4)` for BC, Train-only `MinMaxScaler(0, pi)` | **FROZEN** |
| **Model Architectures** | 12 candidates (`L in {1,2,4,6}` x `{none, linear, circular}`) verified under `v2.0-canonical-dag` | **FROZEN** |
| **Trained Parameters** | All `360` clean-trained `.npz` checkpoints archived in `results_v3_1/checkpoints/` | **FROZEN** |
| **Hyperparameters** | `epochs=25, batch_size=16, Adam lr=0.06, patience=8, logit_scale=3.0`, `Tuned_RFF` (`n_components=50`, 20 Optuna 5-fold train-CV trials) | **FROZEN** |
| **Selection Policy & Budget** | `ResourceBudget(4, 35, 24, 100, 80)`, penalties `(0.15, 0.10, 0.20)`, architecture already selected per `(dataset, seed, p)` on `X_val` | **FROZEN** |
| **Primary Metrics** | Macro F1, Balanced Accuracy, Accuracy, Precision, Recall, MCC, ROC-AUC, Canonical Depth, CNOTs, Selected Inference Time | **FROZEN** |
| **Statistical Protocol** | Paired descriptive stats + 2000-resample 95% bootstrap CIs (`STATISTICAL_PROTOCOL_REVIEW.md`); repeated-holdout caveat on BC | **FROZEN** |

---

## 3. Unlock Protocol Required Next

1. Inspect the validation findings in [EXPERIMENTAL_RESULTS_SUMMARY.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/EXPERIMENTAL_RESULTS_SUMMARY.md) and [CLAIM_EVIDENCE_MATRIX.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/CLAIM_EVIDENCE_MATRIX.csv).
2. Decide whether to evaluate the frozen `results_v3_1/` policies once on the sealed 20% `X_test, y_test` partitions (including evaluating whether to report $(\lambda_g,\lambda_d,\lambda_r)=(0.15,0.10,0.20)$ honestly alongside `budget_constrained_val` as pre-frozen comparators rather than post-hoc re-tuning penalties on test data).
3. Explicitly authorize **one-time test evaluation** (`results_v3_1/test/`). Until that approval is granted, the test split remains strictly sealed.
