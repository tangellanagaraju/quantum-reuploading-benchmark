# Phase 13B Independent Review Correction & Readiness Report

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Date:** 2026-12-01  
**Gate Status:** **STOPPED AT RESEARCHER APPROVAL CHECKPOINT (`test_split_access: LOCKED_UNTIL_USER_APPROVAL`, Full v3.1 Run NOT Started)**

---

## 1. Existing Experiment Execution Status (Summary)

- **`results_v2/pilot/` (Protocol v3.0):** Complete (`2` seeds `[42, 123]`, `breast_cancer` & `moons`, `4` noise rates, `48` checkpoints, `7` CSVs, `5` figure sets). Retained untouched; see [EXPERIMENT_EXECUTION_STATUS.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/EXPERIMENT_EXECUTION_STATUS.md).
- **`results_v2/full/` (Protocol v3.0 Partial Run):** **Interrupted cleanly (0 running processes, 0 temp files).** `72/72` Bell probe rows finished, **`4/30`** shards completed (`breast_cancer_{42,123,2024}`, `moons_42`), **`76/360`** `.npz` checkpoints saved cleanly (`284` circuits remaining + Aer hardware runs).

---

## 2. Newly Identified Scientific & Software Issues (Phase 13B Tasks 2–9)

| Issue ID | Review Finding Verified in Code / Data | Severity | Resolution Status |
|---|---|---|---|
| **13B-01** | Protocol v3.0 stated `N=300` for Moons/Circles, whereas canonical `src/datasets/dataset_loader.py` generates `N=200` (`120/40/40` splits). | High | **VERIFIED** ([CANONICAL_DATASET_REPORT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/CANONICAL_DATASET_REPORT.md)) |
| **13B-02** | `controller.py`, `adaptive_qnn.py`, `resource_optimizer.py`, and `circuit_converter.py` disagreed on circuit depth (`10` vs `11`, `30` vs `42` on 4q `L6_circular`), controller omitted `n_q+1` readout params, `is_architecture_feasible` ignored `max_qubits`, and `create_qiskit_drq_circuit` dropped all CNOTs on `"circular"`. | Critical | **VERIFIED** ([CIRCUIT_RESOURCE_VERIFICATION.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/CIRCUIT_RESOURCE_VERIFICATION.csv)) |
| **13B-03** | Ambiguous methodology wording risked conflating noiseless-train + known-noise selection with noise-aware training or online Bell-probe selection. | High | **VERIFIED** ([BASELINE_DEFINITION_REPORT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/BASELINE_DEFINITION_REPORT.md)) |
| **13B-04** | `resource_unaware` and `per_noise_val_tuned` were redundant aliases executing identical code inside `NoiseAwareController`; lacked `unconstrained_val_tuned` and `global_best_fixed`. | High | **VERIFIED** (`src/optimization/controller.py`) |
| **13B-05** | `ParameterMatchedNN` used fixed `hidden_layer_sizes=(6,)` (`193`, `37`, `25` params) without true depth-wise parameter matching; lacked tuned classical Fourier comparator in `v2` runners. | High | **VERIFIED** (Renamed **`CompactMLP`**, added train-CV **`Tuned_RFF`**) |
| **13B-06** | Protocol v3.0 claimed "non-inferiority" without a margin ($\Delta_{\mathrm{NI}}$) and treated overlapping `breast_cancer` splits like independent synthetic realizations. | Critical | **VERIFIED** ([STATISTICAL_PROTOCOL_REVIEW.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/STATISTICAL_PROTOCOL_REVIEW.md)) |
| **13B-07** | Checkpoints lacked SHA-256 manifest verification across code, splits, and resource versions; overhead logs combined selection/evaluation times without separating library training cost vs inference savings. | High | **VERIFIED** ([EXPERIMENT_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/EXPERIMENT_MANIFEST.json), [COMPUTATIONAL_OVERHEAD_RESULTS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/COMPUTATIONAL_OVERHEAD_RESULTS.csv)) |

---

## 3. Corrected Implementation Details

1. **Canonical Resource Accounting (`src/optimization/resource_optimizer.py`, `controller.py`, `adaptive_qnn.py`, `circuit_converter.py`):**
   - Implemented `compute_dag_circuit_depth` and `compute_canonical_circuit_resources` (`RESOURCE_ACCOUNTING_VERSION = "v2.0-canonical-dag"`), enforcing exact `3*n_q*L + n_q + 1` trainable parameters and exact ASAP DAG depth (`6, 11, 21, 31` for 4q linear; `7, 14, 28, 42` for 4q circular; `5, 10, 20, 30` for 2q circular).
   - Fixed `is_architecture_feasible` to enforce `n_qubits <= budget.max_qubits`.
   - Fixed `create_qiskit_drq_circuit` to construct circular CNOTs (`qc.cx(i, (i+1)%n_qubits)`).
   - Verified `24 / 24` architectures (`n_q in {2,4}`, `L in {1,2,4,6}`, `ent in {none,linear,circular}`) match live `qml.specs()` depth & gate counts and live Qiskit `qc.depth() - 1` identically.
2. **Non-Redundant Policies (`src/optimization/controller.py`):**
   - Implemented distinct policies: `objective_adaptive`, `noise_unaware`, `rule_based`, `budget_constrained_val`, `unconstrained_val_tuned` (ignores `ResourceBudget`, thus selecting e.g. 4q `L6_circular` at depth `42` when validation loss is lowest), and `select_global_best_fixed`.
3. **Corrected Classical Baselines (`src/classical_models/mlp.py`, `scripts/run_full_revalidation_v3_1.py`):**
   - Added `count_mlp_trainable_params` and `build_compact_mlp` (`CompactMLP`); integrated `tune_rff` (`Tuned_RFF`, 20 Optuna trials x 5-fold StratifiedKFold CV strictly on `X_train`, zero val/test leakage).

---

## 4. Automated Test Outcomes

- **Canonical Accounting + Controller + Gradient Regression Targeted Run:** `66 passed in 109.08s` (`tests/test_resource_accounting_canonical.py`, `test_adaptive_circuit.py`, `test_adaptive_controller.py`, `test_training_gradients.py`, `test_resource_optimization.py`, `test_resource_constraints.py`, `test_hardware_circuit_conversion.py`).
- **Full Repository Suite (`pytest tests/ -v`):** **`270 passed, 1 warning in 178.02s (0:02:58)`** (0 failed, 0 skipped; 1 scikit-learn `FutureWarning` on `penalty` deprecation in `LogisticRegression`). Full terminal log archived at [results_v2/phase13b_pytest_full.log](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v2/phase13b_pytest_full.log).
- **Lint (`ruff check`):** Clean (`All checks passed!`) across modified source, test, and `v3_1` runner files.

---

## 5. Affected Legacy Results vs. Valid Existing Experiments

- **Previously Affected Results (`CIRCUIT_RESOURCE_VERIFICATION.csv` & `EXPERIMENT_MANIFEST.json`):**
  - All `24 / 24` candidate profiles had legacy resource discrepancies (every controller candidate omitted `n_q + 1` readout params; `4q` linear/circular & `2q` circular underestimated logical depth; `4q L6_circular` depth `42 > 35` was falsely admitted into the feasible pool instead of excluded, changing `n_feasible_candidates` from `12` to `11`).
  - `2 / 80` pilot controller decisions (`moons`) selected `L6_circular` (`30` canonical depth vs `24` legacy). On `breast_cancer`, `0` pilot/partial shards picked `L6_circular`, though `D_norm` penalties used biased depths (`10/35` vs `11/35`).
  - The `4` partial shards in `results_v2/full/shards/` used old `v3.0` policies (`resource_unaware`/`per_noise_val_tuned`) and `v3.0` classical baselines (`ParameterMatchedNN` without `Tuned_RFF`) -> **marked `INCOMPATIBLE_WITH_v3_1` for policy/classical reuse**.
- **Valid Existing Assets:**
  - All `72 / 72` Bell-probe rows (`pilot` & `full`) remain valid (2-qubit parity probe is independent of depth/controller policies).
  - All **`124` saved `.npz` model checkpoints** (`48` pilot + `76` partial `full`) match verified SHA-256 dataset splits and clean-trained QNode unitaries (`weights_and_unitary_valid = True`), and are mathematically reusable ONLY if validated by SHA-256 manifest and re-profiled under canonical accounting (`scripts/run_full_revalidation_v3_1.py`).

---

## 6. Required Reruns, Proposed Protocol v3.1 & Computational Cost

- **Proposed Protocol:** **Version `3.1-phase13b-corrected`** ([REVISED_EXPERIMENTAL_PROTOCOL_v3_1.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/REVISED_EXPERIMENTAL_PROTOCOL_v3_1.md), [configs/revised_protocol_v3_1.yaml](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/configs/revised_protocol_v3_1.yaml)).
- **Estimated Wall-Clock Compute (`3` workers):**
  - **Option A (Fresh `v3.1` full run, no `.npz` reuse):** ~**95–120 min** (`10` seeds $\times$ `3` datasets $\times$ `6` noise rates + `Tuned_RFF` CV + hardware Aer check).
  - **Option B (Manifest-verified reuse of `76` valid `.npz` weights + complete `v3.1` classical/remaining training/re-evaluation):** ~**55–75 min** (`30`–`45` min saved on already-trained `breast_cancer` circuits).

---

## 7. Remaining Blockers & Final Held-Out Test Readiness

1. **Blocker 1 (Awaiting PI Approval):** Full 10-seed `v3.1` sweep ([scripts/run_full_revalidation_v3_1.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/scripts/run_full_revalidation_v3_1.py)) will NOT execute until you choose Option A or Option B.
2. **Blocker 2 (Awaiting Separate Post-Validation Approval):** 20% Held-Out Test Split remains strictly **LOCKED** (`test_split_access: LOCKED_UNTIL_USER_APPROVAL`, `test_split_accessed: false`).
3. **Blocker 3 (Optional/External):** Live IBM Quantum physical backend execution remains blocked without an IBM Quantum API token (simulation uses clearly labeled transmon-inspired Aer models).
