# Checkpoint & Shard Integrity Verification Report (Phase 13B)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-01  
**Audit Scope:** Task 8 — Cryptographic SHA-256 verification of datasets, code, configs, checkpoints, and partial shards prior to any reuse.  
**Machine-Readable Manifest:** [EXPERIMENT_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/EXPERIMENT_MANIFEST.json)

---

## 1. Cryptographic Verification Method

All cached artifacts under `results_v2/pilot/` and `results_v2/full/` were audited against canonical Phase 13B definitions without modifying any existing file:
1. **Code & Config Hashes:** Recorded SHA-256 digests for `src/datasets/dataset_loader.py`, `src/preprocessing/data_loader.py`, `src/optimization/resource_optimizer.py`, `controller.py`, `src/adaptive_circuits/adaptive_qnn.py`, `noise_aware_drq.py`, `circuit_converter.py`, `src/classical_models/{mlp,rff_baseline}.py`, and `configs/revised_protocol_v3{_1}.yaml`.
2. **Dataset & Split Digests (`train` + `val` only; `test` partition untouched):** Generated SHA-256 digests over contiguous `(X_train_reduced, y_train, X_val_reduced, y_val)` arrays across all `3` canonical datasets (`breast_cancer`, `moons`, `circles`) $\times$ `10` seeds (`30` split hashes).
3. **Checkpoint Audit Criteria:** Checked every `.npz` + `.json` file against:
   - Canonical dataset identity & split SHA-256 match
   - `n_qubits`, `depth`, `entanglement`, `noise_rate == 0.0`, `alpha == 1.0`, `seed`
   - QNode unitary structure (noiseless `RX, RY, RZ` + CNOT ladder + `meas_weights` + `bias`)
   - Saved `.json` resource metadata vs. canonical ASAP DAG accounting (`RESOURCE_ACCOUNTING_VERSION = "v2.0-canonical-dag"`)

---

## 2. Audit Results Summary (`EXPERIMENT_MANIFEST.json`)

| Artifact Pool | Count | Unitary & Weights Valid? | Saved Resource Metadata Matches `v2.0-canonical-dag`? | Compatibility Classification |
|---|---:|---|---|---|
| **`results_v2/pilot/checkpoints/*.npz`** | **48** | **Yes (48/48)** | **Partial (20 match / 28 mismatch)** | **`COMPATIBLE_WEIGHTS_ONLY_REQUIRE_REACCOUNTING`** |
| **`results_v2/full/checkpoints/*.npz`** | **76** | **Yes (76/76)** | **Partial (34 match / 42 mismatch)** | **`COMPATIBLE_WEIGHTS_ONLY_REQUIRE_REACCOUNTING`** |
| **`results_v2/full/shards/*.json`** (v3.0 partial) | **4** | N/A (policy & classical tables) | **No (4/4 incompatible with v3.1)** | **`INCOMPATIBLE_WITH_v3_1` (Do Not Reuse)** |

*(Total audited checkpoints = `124`: `54` already happened to match canonical depth & param fields where `entanglement=="none"` or `2q linear`, while `70` carried legacy `controller` depth `10`/`20`/`30` vs canonical `11`/`21`/`31`/`42` in their `.json` metadata.)*

---

## 3. Exact Reuse vs. Invalidation Rules Enforced

1. **Why `.npz` Trained Quantum Weights (`124` checkpoints) Are Mathematically Valid Under Manifest Gate:**
   - The canonical dataset loader (`src/datasets/dataset_loader.py`), preprocessing (`n_components=4/2`, `MinMaxScaler(0, pi)`), QNode gate unitaries (`_build_train_qnode`, `_build_eval_qnode` in `adaptive_qnn.py`), and training hyperparameters (`epochs=25, batch_size=16, lr=0.06, patience=8, logit_scale=3.0`) did **not** change between Protocol v3.0 and v3.1.
   - Provided `_verify_and_locate_compatible_ckpt` (`scripts/run_full_revalidation_v3_1.py`) verifies exact `n_qubits`, `depth`, `entanglement`, `noise_rate == 0.0`, `alpha == 1.0`, `seed`, and overwrites `.json` metadata with `compute_canonical_circuit_resources(...)`, those `76` `full` `.npz` weight tensors represent valid clean-trained models.
2. **Why `4` Completed `results_v2/full/shards/*.json` & Legacy Policy CSVs MUST NOT Be Merged Directly into v3.1:**
   - They used legacy `controller.py` depth & parameter accounting (`10` vs `11`, `30` vs `42` on 4q `L6_circular`, missing `readout_params`).
   - They evaluated redundant `resource_unaware`/`per_noise_val_tuned` policies instead of `budget_constrained_val`, `unconstrained_val_tuned`, and `global_best_fixed`.
   - They omitted `Tuned_RFF`, retained the misnamed `ParameterMatchedNN` label (`CompactMLP`), and lacked separated overhead columns (`selected_inference_time_s`, `total_library_train_time_s`).
   - Therefore, zero shard JSONs are reused blindly; Protocol v3.1 re-runs evaluations/selections cleanly into `results_v3_1/`.
