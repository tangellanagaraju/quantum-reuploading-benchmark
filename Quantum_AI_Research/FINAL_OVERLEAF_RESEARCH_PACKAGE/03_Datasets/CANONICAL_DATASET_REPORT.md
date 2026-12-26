# Canonical Dataset Documentation Report (Phase 13B)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-01  
**Audit Scope:** Task 2 — Resolving the 200 vs. 300 synthetic sample discrepancy and establishing canonical loader specifications.

---

## 1. Canonical Loader Identification & Discrepancy Resolution

The repository contains two dataset modules preserved from different research phases:
1. **Canonical Experimental Loader (Active for v2 Pilot, Partial Full Sweep, and Protocol v3.1):**
   `src/datasets/dataset_loader.py` (`load_raw_dataset`, `prepare_stratified_splits`, `preprocess_features`).
2. **Legacy Phase 8 Preprocessing Loader (Retained for `tests/test_data_loader.py` compatibility):**
   `src/preprocessing/data_loader.py` (uses `n_samples=300` with fixed `random_state=SEED=42` for `moons` and `circles`).

**Root Cause of Protocol v3.0 Discrepancy:**  
`REVISED_EXPERIMENTAL_PROTOCOL.md` (v3.0) cited `N=300` for Two Moons and Concentric Circles based on `src/preprocessing/data_loader.py`, whereas the active experimental runner (`scripts/run_pilot_revalidation_v2.py` & `scripts/run_full_revalidation_v2.py`) imported `src/datasets/dataset_loader.py`, generating `N=200` samples (`120` train / `40` val / `40` test). Per Task 2 instructions, **200-sample synthetic generation in `src/datasets/dataset_loader.py` is explicitly preserved untouched** for strict comparability across pilot runs and existing checkpoints, and Protocol v3.1 (`configs/revised_protocol_v3_1.yaml`) corrects the specification to `200`.

---

## 2. Exact Canonical Dataset Specifications (`src/datasets/dataset_loader.py`)

| Dataset | Generation / Source | Total Samples ($N$) | Raw Features ($d$) | Class Distribution (`0` vs `1`) | Qubits ($n_q$) | Splits (60/20/20: Train / Val / Test) | Seed & Statistical Independence Regime |
|---|---|---:|---:|---|---:|---|---|
| **`breast_cancer`** | `sklearn.datasets.load_breast_cancer()` | **569** | 30 | 212 Malignant (`0`) / 357 Benign (`1`), balance `0.5938` | 4 | **341 / 114 / 114** | Fixed real dataset; `seed` controls stratified split only (**repeated-holdout dependent**) |
| **`moons`** | `sklearn.datasets.make_moons(n_samples=200, noise=0.15, random_state=seed)` | **200** | 2 | 100 (`0`) / 100 (`1`), balance `1.0000` | 2 | **120 / 40 / 40** | Fresh synthetic generation per `seed` (**independent realizations**) |
| **`circles`** | `sklearn.datasets.make_circles(n_samples=200, noise=0.10, factor=0.5, random_state=seed)` | **200** | 2 | 100 (`0`) / 100 (`1`), balance `1.0000` | 2 | **120 / 40 / 40** | Fresh synthetic generation per `seed` (**independent realizations**) |

*(Additional repository benchmark definitions in `src/datasets/dataset_loader.py` not in the core 3-dataset v3.1 sweep: `iris` $N=100, d=4$, `wine` $N=130, d=13$, `sonar` $N=208, d=60$.)*

---

## 3. Canonical Split & Preprocessing Pipeline (Zero Leakage)

For every `(dataset, seed)` pair (`seed in [42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512]`):
1. **Stratified 60/20/20 Partitioning (`prepare_stratified_splits`):**
   - Step 1: `train_test_split(X, y, test_size=0.40, random_state=seed, stratify=y)` isolates `60%` Train (`341` BC, `120` Moons/Circles).
   - Step 2: `train_test_split(X_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp)` divides remaining `40%` equally into `20%` Validation and `20%` Held-Out Test.
   - Held-Out Test partition (`test`) remains **LOCKED** (`test_split_access: LOCKED_UNTIL_USER_APPROVAL`).
2. **Feature Preprocessing (`preprocess_features`, fitted strictly on `X_train`):**
   - **`full` view (`Full_Features`):** `StandardScaler()` fitted on `X_train` and applied to `X_val` (zero leakage).
   - **`reduced` view (`Reduced_Features` for Quantum & Reduced Classical):**
     - If `n_components < orig_dim` (`breast_cancer`: `4 < 30`): `PCA(n_components=4, random_state=42)` fitted on standardized `X_train` only.
     - If `n_components == orig_dim` (`moons`, `circles`: `2 == 2`): skips PCA (`X_tr_pca = X_tr_full.copy()`).
     - `MinMaxScaler(feature_range=(0.0, pi))` fitted on `X_tr_pca` only and applied to `X_va_pca`, mapping training coordinates into $[0, \pi]$ for $R_X, R_Y$ angle re-uploading.

---

## 4. Verification Status

- Verified against pilot logs (`pilot_classical_baselines.csv`: `n_train=341, n_val=114` for `breast_cancer`; `n_train=120, n_val=40` for `moons`) and exact SHA-256 `(X_train, y_train, X_val, y_val)` digests recorded in [EXPERIMENT_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/EXPERIMENT_MANIFEST.json).
