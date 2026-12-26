# Revised Experimental Protocol (Version 3.1 — Phase 13B Audit Corrections)

**Researcher:** Tangella Nagaraju  
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Date:** 2026-12-01  
**Machine-Readable Config:** [configs/revised_protocol_v3_1.yaml](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/configs/revised_protocol_v3_1.yaml)  
**Supersedes (Preserved Intact):** `REVISED_EXPERIMENTAL_PROTOCOL.md` (v3.0) and `research_paper/experimental_protocol.md` (v2.0)  
**Held-Out Test Partition Policy:** **LOCKED (`test_split_access: LOCKED_UNTIL_USER_APPROVAL`)**  
**Full 10-Seed v3.1 Execution Status:** **AWAITING RESEARCHER APPROVAL (DO NOT LAUNCH AUTOMATICALLY)**

---

## 1. Protocol Amendment Audit Trail (v3.0 -> v3.1)

Every amendment below was triggered by the Phase 13B independent scientific review **prior** to completing the 10-seed sweep or accessing held-out test data:

| Domain | Protocol v3.0 Issue | Protocol v3.1 Correction |
|---|---|---|
| **Dataset Sizes (`CANONICAL_DATASET_REPORT.md`)** | Listed `300` samples for `moons` & `circles` (from legacy `data_loader.py`) while runner loaded `200` | Locks canonical loader `src/datasets/dataset_loader.py`: `breast_cancer` ($N=569$: `341/114/114`), `moons` ($N=200$: `120/40/40`), `circles` ($N=200$: `120/40/40`). Zero silent changes. |
| **Circuit Resource Accounting (`CIRCUIT_RESOURCE_VERIFICATION.csv`)** | Divergent depth formulas (`controller.py` vs `adaptive_qnn.py`), missing circular CNOT in Qiskit converter, missing `readout_params` (`n_q+1`) in controller, unchecked `max_qubits` | Single `compute_canonical_circuit_resources` (ASAP DAG depth verified against `qml.specs()` & `create_qiskit_drq_circuit().depth()-1`); `L6_circular` (4q, depth `42 > 35`) now properly rejected as infeasible. |
| **Training vs. Selection Framing** | Ambiguity over whether training used noise or online probe feedback | Explicitly defines paradigm as **clean noiseless training (`default.qubit`) followed by known-noise validation selection (`default.mixed`)**. Prohibits claiming noise-aware training or online probe-driven selection. |
| **Controller Comparators (`BASELINE_DEFINITION_REPORT.md`)** | `resource_unaware` and `per_noise_val_tuned` executed identical code | Splits into **`budget_constrained_val`** (within `ResourceBudget`) vs. **`unconstrained_val_tuned`** (ignoring `ResourceBudget`), and adds **`global_best_fixed`**. |
| **Classical Baselines** | `ParameterMatchedNN` had unverified param count; missing Fourier comparator | Renames to **`CompactMLP`** (exact counts: `193` / `37` / `25` params) and adds train-CV tuned **`Tuned_RFF`** (`RBFSampler(50)` + `LogisticRegression`, `51` weights, 20 Optuna trials x 5-fold CV strictly on `X_train`). |
| **Statistical Design (`STATISTICAL_PROTOCOL_REVIEW.md`)** | Claimed "non-inferiority" without a margin; treated overlapping BC splits identically to independent synthetic seeds | Drops unsupported non-inferiority claims; uses **paired descriptive summaries + 95% paired bootstrap intervals**; separates **repeated-holdout dependence** (`breast_cancer`) from **independent synthetic seeds** (`moons`, `circles`). |
| **Overhead Decomposition (`COMPUTATIONAL_OVERHEAD_RESULTS.csv`)** | Single combined overhead column obscured full candidate library training cost | Logs `cand_train_time_s`, `total_library_train_time_s`, `noisy_val_eval_time_s`, `selection_time_s`, `bell_probe_overhead_s`, `selected_inference_time_s`, plus logical & transpiled counts separately. |

---

## 2. Impact on Existing Runs & Required Partial vs. Full Reruns (Task 10)

- **Pilot (`results_v2/pilot/`, v3.0)** & **Partial Full Sweep (`results_v2/full/`, 4 completed shards, 76 saved `.npz` checkpoints):**
  - All `124` saved `.npz` checkpoints match identical canonical `(X_train, y_train, X_val, y_val)` SHA-256 digests, clean statevector training hyperparameters, and unitary rotation/CNOT structures (**weights reusable only with strict manifest verification in `EXPERIMENT_MANIFEST.json`**).
  - However, shard selection logs and classical CSVs in `v3.0` are **not directly compatible with v3.1** because they lack `CompactMLP`/`Tuned_RFF`, `unconstrained_val_tuned`/`global_best_fixed`, split overhead decomposition, and used legacy `10/30` depth accounting instead of `11/42`.
- **Execution Runner Prepared (Not Started):** [scripts/run_full_revalidation_v3_1.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/scripts/run_full_revalidation_v3_1.py) writes cleanly to `results_v3_1/` ONLY when passed `--confirm-run` after explicit user approval.

---

## 3. Pre-Authorization Computational Cost Estimate

Using verified timing data from completed `v2` pilot & partial `full` runs (`3` parallel workers, `OMP_NUM_THREADS=1`):
- **Option A — Full Fresh `v3.1` Run (all 30 `(dataset, seed)` jobs from scratch, no checkpoint reuse):**
  - `10` `breast_cancer` seeds (~`19.5 min`/seed sequential $\div 3$ workers) $\approx$ **`65–75 min`**
  - `10` `moons` + `10` `circles` seeds (~`3.2 min`/seed $\div 3$ workers) $\approx$ **`22–28 min`**
  - Classical (`Tuned_RFF` Optuna CV across 60 train splits) + noisy evaluation + hardware Aer check $\approx$ **`10–15 min`**
  - **Total Estimated Wall Time (Option A):** **~95–120 minutes** (~1.6–2.0 hours).
- **Option B — Manifest-Verified Weight Reuse + Complete Policy/Classical/Remaining Training (`v3.1` with verified `.npz` reuse for 76 existing clean checkpoints):**
  - Skips `76 / 360` already-trained checkpoints (including ~`66 / 120` heavy `breast_cancer` circuits!) while retraining all missing `breast_cancer` (`54` circuits), `moons` (`108`), `circles` (`120`), and running ALL `v3.1` classical baselines, `global_best_fixed`, `budget_constrained_val`, `unconstrained_val_tuned`, `objective_adaptive`, and split overhead logs fresh.
  - **Total Estimated Wall Time (Option B):** **~55–75 minutes** (~0.9–1.25 hours).
- **Held-Out Test Evaluation:** Remains strictly **LOCKED** (`0` test calls) until after `v3.1` validation review and separate explicit approval.
