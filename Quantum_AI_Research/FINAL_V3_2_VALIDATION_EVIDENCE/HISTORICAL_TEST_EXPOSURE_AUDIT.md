# Historical Test Exposure & Split Overlap Audit (Phase 13E — Priority 1)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Audit Date:** 2026-12-02  
**Canonical Evidence Matrix:** [DATASET_SPLIT_OVERLAP_MATRIX.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/DATASET_SPLIT_OVERLAP_MATRIX.csv)  
**Held-Out Test Partition Policy:** **LOCKED (`test_split_access: LOCKED_UNTIL_USER_APPROVAL`)**

---

## 1. Purpose & Corrected Scientific Assessment

[FINAL_TEST_READINESS_REPORT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_TEST_READINESS_REPORT.md) previously proposed mitigating Phase 4 `breast_cancer` test-partition access (`seed=42`) by reporting an $n=9$ sensitivity breakdown over the remaining nine seeds (`seed != 42`). **That reasoning is scientifically invalid for a fixed-corpus dataset:** because the Wisconsin Breast Cancer Diagnostic dataset (`sklearn.datasets.load_breast_cancer`) contains the exact same $N = 569$ observations across every seed, re-partitioning those $569$ observations into `60/20/20` stratified splits (`341 / 114 / 114`) reuses observations that were already exposed in Phase 4's `seed=42` test set.

To quantify exact observation-level overlap **without evaluating any model on any held-out test partition**, we reconstructed observation indices deterministically from `src/preprocessing/data_loader.py` (historical Phase 4 `seed=42`, `test_size=0.20` first) and `src/datasets/dataset_loader.py` (canonical Protocol v3.1 `test_size=0.40 -> val=0.50 / test=0.50` across all 10 seeds) in [DATASET_SPLIT_OVERLAP_MATRIX.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/DATASET_SPLIT_OVERLAP_MATRIX.csv).

---

## 2. Exact Observation-Level Overlap Results

### 2.1 Fixed Corpus: Breast Cancer (`N = 569`)
Phase 4 (`src/preprocessing/data_loader.py`, `seed=42`) placed `114` fixed patient records in `breast_cancer_test`. Comparing those exact `114` sample indices against every canonical Protocol v3.1 split (`341` train / `114` val / `114` test):

| Canonical `v3_1` Seed | `hist_test` in `v3_1_train` | `hist_test` in `v3_1_val` | `hist_test` in `v3_1_test` | `% v3_1_test` in `hist_test` | Total `hist_test` Obs Present Across Seed |
|---:|---:|---:|---:|---:|---:|
| `42` | `0` | `64` (`56.14%` of val) | `50` (`43.86%` of test) | `43.86%` | `114 / 114` |
| `123` | `64` | `28` | `22` | `19.30%` | `114 / 114` |
| `2024` | `69` | `21` | `24` | `21.05%` | `114 / 114` |
| `2025` | `79` | `22` | `13` | `11.40%` | `114 / 114` |
| `2026` | `72` | `26` | `16` | `14.04%` | `114 / 114` |
| `7` | `69` | `21` | `24` | `21.05%` | `114 / 114` |
| `13` | `68` | `21` | `25` | `21.93%` | `114 / 114` |
| `99` | `65` | `25` | `24` | `21.05%` | `114 / 114` |
| `256` | `74` | `19` | `21` | `18.42%` | `114 / 114` |
| `512` | `64` | `25` | `25` | `21.93%` | `114 / 114` |

**Key Audit Findings:**
1. **`seed=42` Val vs. Test Split Mismatch:** Even at `seed=42`, Phase 4's split (`test_size=0.20` first) differs from Protocol v3.1 (`test_size=0.40` first, then 50/50 val/test). Consequently, `64` historical Phase 4 test samples fell into `v3_1_val`, and `50` (`43.86%`) fell into `v3_1_test`.
2. **All Remaining Nine Seeds (`n=9`) Also Overlap Historical Test Observations:** Across seeds `{123, 2024, 2025, 2026, 7, 13, 99, 256, 512}`, **`64` to `79` historical Phase 4 test observations (`18.77%–23.17%`) reside inside `v3_1_train`**, `19–28` (`16.67%–24.56%`) reside in `v3_1_val`, and `13–25` (`11.40%–21.93%`) reside in `v3_1_test`.
3. **Mandatory Disclosure:** The nine remaining Breast Cancer seeds (`seed != 42`) MUST **NOT** be described as untouched, uncontaminated, or independent test observations.

### 2.2 Synthetic Datasets: Two Moons & Concentric Circles
- Phase 4 (`src/preprocessing/data_loader.py`) generated `N=300` samples fixed at `random_state=42`.
- Canonical Protocol v3.1 (`src/datasets/dataset_loader.py`) generates `N=200` fresh draws parameterized by `random_state=seed` (`moons`: `noise=0.15`; `circles`: `noise=0.10, factor=0.5`).
- Exact 2D coordinate matching across all 10 seeds (`DATASET_SPLIT_OVERLAP_MATRIX.csv` lines 12–31) shows **`0 / 60` overlaps against Phase 4 test observations across ALL `10` seeds on both `moons` and `circles`** (`0` in `train`, `0` in `val`, `0` in `test`). (Comparing full raw pools, `circles seed=42` shared `1` incidental non-test coordinate `(-0.7058732551, 0.6036534168)` between Phase 4 non-test index `11` and `v3_1_train` index `70` due to shared `random_state=42`; `v3_1_val` and `v3_1_test` have `0` overlaps.)

---

## 3. Impact on Protocol v3.1 & Required Remedy Before Unlocking Held-Out Test

Although no Protocol v3.1 hyperparameter (`lambda_g, lambda_d, lambda_r`), checkpoint weight, or architecture-selection decision ever consumed any Phase 4 or Protocol v3.1 test metric (confirmed via code audit of `scripts/run_full_revalidation_v3_1.py`), the `N=569` Breast Cancer dataset carries historical corpus-level exposure (`20%` of the 569 observations were touched by Phase 4 scripts). Therefore:
1. Any final publication claim involving `breast_cancer` **must disclose** this historical corpus-level exposure rather than claiming clean out-of-corpus independence on the 9 non-42 seeds.
2. To provide a genuinely **zero-historical-exposure real tabular clinical/biomedical test benchmark** before final manuscript claims, see [UPDATED_FINAL_TEST_READINESS_REPORT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/UPDATED_FINAL_TEST_READINESS_REPORT.md) (recommending whether to add an untouched external tabular dataset or strictly caveat `breast_cancer` corpus history prior to unlocking test data).
