# Frozen Experimental Protocol (Phase 13D — Pre-Test Lock)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Freeze Date:** 2026-12-02  
**Frozen Manifest:** [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json)  
**Preserved Prior Protocols:** `research_paper/experimental_protocol.md` (v2.0), `REVISED_EXPERIMENTAL_PROTOCOL.md` (v3.0), `REVISED_EXPERIMENTAL_PROTOCOL_v3_1.md` (v3.1)  
**Held-Out Test Partition Policy:** **LOCKED UNTIL EXPLICIT RESEARCHER APPROVAL (`test_split_access: LOCKED_UNTIL_USER_APPROVAL`)**

---

## 1. Frozen Software & Source Versions (`FINAL_MODEL_MANIFEST.json`)

- **Runtime:** Python `3.14.10` on Windows (`numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `pennylane 0.45.1`, `pennylane-lightning 0.45.0`, `qiskit 2.6.2`, `qiskit-aer 0.18.4`, `torch 2.15.0`, `matplotlib 3.11.2`, `optuna 5.1.0`, `pytest 9.2.0`, `ruff 0.17.6`).
- **Resource Accounting Version:** `v2.0-canonical-dag` (verified 24/24 matches against PennyLane `qml.specs()` and Qiskit `QuantumCircuit` in `tests/test_resource_accounting_canonical.py`).
- **Automated Regression Verification:** `270 passed, 1 warning in 178.02s` (`results_v2/phase13b_pytest_full.log`); `ruff check`: `0` errors.

---

## 2. Frozen Datasets, Partitions & Preprocessing (`src/datasets/dataset_loader.py`)

| Dataset | Generation / Corpus | Total $N$ | Features -> Qubits | Train / Val / Test (60/20/20) | Independence & Contamination Audit |
|---|---|---:|---:|---|---|
| **`breast_cancer`** | `load_breast_cancer()` | `569` | `30 -> 4` (PCA on Train) | `341 / 114 / 114` | Repeated holdout across 10 seeds; legacy Phase 4 (`run_baselines.py`) previously accessed `seed=42` `data/processed/breast_cancer_test.npy`. Zero Phase 13A/B/C model ever touched `test`; Phase 13D test analysis will report **both all 10 seeds and a sensitivity subset of the 9 fresh seeds (`seed != 42`)**. |
| **`moons`** | `make_moons(200, noise=0.15, random_state=seed)` | `200` | `2 -> 2` (no PCA) | `120 / 40 / 40` | Independent fresh synthetic realization per seed (`200`-sample generator untouched by legacy `300`-sample `seed=42` Phase 4). |
| **`circles`** | `make_circles(200, noise=0.10, factor=0.5, random_state=seed)` | `200` | `2 -> 2` (no PCA) | `120 / 40 / 40` | Independent fresh synthetic realization per seed. |

- **Preprocessing Pipeline (Train-only):** `StandardScaler` -> `PCA(n_components=4, random_state=42)` (for `breast_cancer` only) -> `MinMaxScaler(feature_range=(0, pi))` fitted strictly on `X_train`.
- **Random Seeds (`n=10`):** `[42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512]`.

---

## 3. Frozen Models, Checkpoints, Budgets & Selection Rules

- **Quantum Candidate Library (`360` frozen checkpoints in `results_v3_1/checkpoints/`):**
  - `L in {1, 2, 4, 6}` $\times$ `entanglement in {"none", "linear", "circular"}`, trained cleanly (`default.qubit`, `backprop`, `epochs=25, batch_size=16, Adam lr=0.06, patience=8, logit_scale=3.0, logaddexp BCE`, weights + `meas_weights` + `bias`).
- **Frozen Resource Budget:** `max_qubits=4, max_circuit_depth=35, max_cnot_gates=24, max_total_gates=100, max_trainable_parameters=80`, `D_max=35.0, G_max=24.0, P_max=80.0`, penalties $(\lambda_g, \lambda_d, \lambda_r) = (0.15, 0.10, 0.20)$.
- **Frozen Architecture Selection Rule (Permitted Validation Information Only):**
  Every adaptive/oracle policy (`objective_adaptive`, `estimated_noise_adaptive`, `budget_constrained_val`, `unconstrained_val_tuned`, `noise_unaware`, `rule_based`, `global_best_fixed`, `NonEntanglingDRQ_Best`, `FixedDRQ_L1/2/4/6`) selects its `(dataset, seed, noise_channel, noise_rate)` architecture strictly from the **frozen validation decisions already recorded in `results_v3_1/`** — **NEVER** re-selected or re-thresholded on held-out `X_test, y_test`.
- **Frozen Classical Baselines (`Full_Features` & `Reduced_Features`):** `DummyMajority`, `LogisticRegression`, `SVM_RBF`, `RandomForest`, `CompactMLP` (`hidden=(6,)`), `Tuned_RFF` (`RBFSampler(50)` + `LogisticRegression`, 20 Optuna 5-fold CV trials strictly on `X_train`), `StandardMLP` (`hidden=(32,)`), all fitted strictly on `X_train` with deterministic `seed`.
- **Frozen Noise Conditions:** Depolarizing (`p in [0.000, 0.001, 0.005, 0.010, 0.020, 0.050]`), plus `amplitude_damping`, `phase_damping`, `bit_flip` at `[0.005, 0.020, 0.050]`, plus Qiskit Aer transmon-inspired simulation (`1024` shots, assumed `T1=50us, T2=70us, p1=0.0005, pcx=0.010, pro=0.015`).

---

## 4. Frozen Metrics & Statistical Methodology

- **Metrics Evaluated on Test:** `accuracy`, `balanced_accuracy`, `precision_macro`, `recall_macro`, `macro_f1`, `mcc`, `roc_auc`, `classification_loss`, confusion matrices (`[[TN, FP], [FN, TP]]`), and `inference_time_s`.
- **Statistical Plan (`STATISTICAL_PROTOCOL_REVIEW.md`):**
  - Strictly paired per `(dataset, noise_channel, noise_rate)` cell ($n=10$), zero pooling across noise conditions.
  - Primary reporting: `mean`, `SD`, `median`, `IQR`, `2000`-resample paired bootstrap `95%` CIs, paired differences ($\Delta$), Cohen's $d_z$, rank-biserial $r$, Wilcoxon signed-rank + Holm-Bonferroni & BH-FDR adjustments (`moons`/`circles` independent realizations; `breast_cancer` explicitly labeled repeated-holdout sensitivity + `9`-fresh-seed `seed!=42` check). No post-hoc hypothesis updates or non-inferiority claims without margin.
