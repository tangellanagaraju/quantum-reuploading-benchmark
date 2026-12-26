# Independent Prediction & Metric Verification Report (Phase 13E — Priority 3)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Audit Date:** 2026-12-02  
**Generated Evidence Files:**  
- [VALIDATION_PREDICTIONS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/VALIDATION_PREDICTIONS.csv) (`139,680` observation-level rows)  
- [INDEPENDENT_METRIC_VERIFICATION.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/INDEPENDENT_METRIC_VERIFICATION.csv) (`2,160` full candidate/seed/noise rows)  
**Test Split Status:** **LOCKED (`test_split_accessed = False`, zero test observations evaluated)**

---

## 1. Verification Methodology

Using our frozen `results_v3_1/checkpoints/` quantum weights (`360` verified `.npz`/`.json` checkpoints) and canonical `train` / `val` splits from `src/datasets/dataset_loader.py`, an independent scratch audit script (`run_priority3_and_4_verification.py`):
1. Loaded each frozen checkpoint cleanly into `AdaptiveDataReuploadingQNN` across all `3` datasets (`breast_cancer`, `moons`, `circles`), `10` canonical seeds, `12` candidate architectures, and all `6` depolarizing noise rates (`0.000, 0.001, 0.005, 0.010, 0.020, 0.050`).
2. Saved every single validation sample's true label, predicted probability `P(y=1|x)`, binary prediction (`P >= 0.5`), logit classification score, and checkpoint SHA-256 digest (`139,680` total rows = `10 * 12 * 6 * (114 + 40 + 40) = 139,680`).
3. Recomputed all eight classification & loss metrics independently using `sklearn.metrics` + `np.logaddexp`: `accuracy`, `balanced_accuracy`, `precision_macro`, `recall_macro`, `macro_f1`, `mcc`, `roc_auc`, and binary cross-entropy `val_loss`.
4. Joined the independently computed metrics against `results_v3_1/full_candidate_results_v3_1.csv` (`2,160` rows) to compute exact absolute discrepancies.

---

## 2. Independent Verification Outcome

| Metric Compared (`2,160` Conditions / `139,680` Sample Predictions) | Max Absolute Discrepancy vs. `full_candidate_results_v3_1.csv` | Status |
|---|---:|---|
| Validation Accuracy (`val_accuracy`) | **`0.000e+00`** | **EXACT MATCH** |
| Validation Balanced Accuracy (`val_balanced_accuracy`) | **`0.000e+00`** | **EXACT MATCH** |
| Validation Precision (`val_precision`) | **`0.000e+00`** | **EXACT MATCH** |
| Validation Recall (`val_recall`) | **`0.000e+00`** | **EXACT MATCH** |
| Validation Macro F1 (`val_macro_f1`) | **`0.000e+00`** | **EXACT MATCH** |
| Validation Matthews Correlation (`val_mcc`) | **`0.000e+00`** | **EXACT MATCH** |
| Validation ROC-AUC (`val_roc_auc`) | **`0.000e+00`** | **EXACT MATCH** |
| Validation BCE Loss (`val_loss`) | **`0.000e+00`** | **EXACT MATCH** |

---

## 3. Scope & Remaining Caveat

- **What Is Proven:** Every validation metric reported in `results_v3_1/full_candidate_results_v3_1.csv`, `full_policy_comparison_v3_1.csv`, and downstream Tables `05, 06, 08, 09, 10` is deterministically reproducible down to machine precision (`max_abs_discrepancy = 0.000e+00`) directly from frozen checkpoints and observation-level predictions in [VALIDATION_PREDICTIONS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/VALIDATION_PREDICTIONS.csv).
- **What Remains Untouched:** Zero held-out test-split predictions exist or were evaluated in this pass.
