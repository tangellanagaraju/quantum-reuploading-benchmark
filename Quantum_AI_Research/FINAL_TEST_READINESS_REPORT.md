# Final Held-Out Test Readiness Report (Phase 13D — Approval Gate)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Audit Date:** 2026-12-02  
**Held-Out Test Partition Policy:** **LOCKED (`test_split_access: LOCKED_UNTIL_USER_APPROVAL`)**

---

## 1. Phase 13A / 13B / 13C Completion Audit (Task 1)

| Phase | Scope & Verification Evidence | Audit Status |
|---|---|---|
| **Phase 13A** | Backed up v1 to `backups/pre_correction_v1/`, restored PennyLane `backprop`/`autograd` gradients, unified BCE loss/label convention, proved v1 stats/HW contradictions, completed pilot runs. | **VERIFIED** |
| **Phase 13B** | Implemented canonical ASAP DAG accounting (`v2.0-canonical-dag`), fixed `create_qiskit_drq_circuit` circular CNOTs, enforced `max_qubits`, eliminated redundant controller policies, renamed `CompactMLP`, added train-CV `Tuned_RFF`, built SHA-256 manifest, verified `270/270` tests + `ruff` 0 errors. | **VERIFIED** |
| **Phase 13C** | Executed complete 10-seed Protocol v3.1 validation sweep (`55.15 min`, `7,992` validation records, zero test access), computed $n=10$ statistics, generated 15 figures (`PDF`/`SVG`/`PNG`), 12 CSV+LaTeX tables, `CLAIM_EVIDENCE_MATRIX.csv`, and `Overleaf_Final_Research_Evidence.zip`. | **VERIFIED** *(Validation Scope)* |

---

## 2. Historical & Current Test-Data Contamination Audit (Task 2)

We inspected all source files in `scripts/` and `experiments/` plus `results/` timestamps directly (rather than trusting config strings):
- **Phase 13A/13B/13C (`v2` pilot, `v2` partial full, `v3_1` full validation):** **ZERO test-partition reads or contamination.** `run_pilot_revalidation_v2.py`, `run_full_revalidation_v2.py`, `run_full_revalidation_v3_1.py`, `run_phase13c_analysis_tables_and_figures.py`, and `Tuned_RFF` CV search accessed strictly `train` and `val` splits.
- **Historical Legacy Phase 4 Scripts (`scripts/run_baselines.py`, `run_experiments.py`, `run_ablation.py`, `generate_notebooks.py`) & `scripts/run_final_evaluation.py`:**
  - `scripts/run_final_evaluation.py --unlocked` was **NOT** executed (`results/tables/final_held_out_test_results.csv` does not exist).
  - Early Phase 4 scripts (`run_baselines.py`, `run_experiments.py`, `run_ablation.py`) **DID** evaluate legacy models on `data/processed/*_test.npy` (`src/preprocessing/data_loader.py` fixed `seed=42` using `N=300` for moons/circles and `N=569` for breast_cancer).
  - **Impact & Mitigation Strategy:** `moons` and `circles` (`v3_1` uses `N=200, random_state=seed`) are independent synthetic draws with zero Phase 4 contamination. For the fixed `breast_cancer` ($N=569$) corpus, no `v3_1` checkpoint, hyperparameter, or selection policy ever used Phase 4 test metrics; nevertheless, to ensure zero suspicion of historical `seed=42` exposure on `breast_cancer`, the unlocked test script will report **both all 10 seeds (`n=10`) AND a sensitivity breakdown over the 9 never-touched seeds (`seed != 42`, `n=9`)**.

---

## 3. Freeze Verification & Expected Held-Out Evaluation Scope (Tasks 3 & 4)

- **Protocol Frozen:** [FROZEN_EXPERIMENTAL_PROTOCOL.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FROZEN_EXPERIMENTAL_PROTOCOL.md)
- **Cryptographic Manifest:** [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json) records SHA-256 digests for `19` core code/config files, `30` canonical train/val splits, and all **`360/360`** trained quantum `.npz`/`.json` checkpoints under `results_v3_1/checkpoints/`.
- **Test Execution Scope (Ready Upon Approval — Zero Retraining Required!):**
  - **Classical Models:** Fit frozen specs (`DummyMajority`, `LogisticRegression`, `SVM_RBF`, `RandomForest`, `CompactMLP`, `StandardMLP`, train-CV `Tuned_RFF`) on `X_train` and evaluate once on `X_test` (`3` datasets $\times$ `10` seeds $\times$ `2` feature sets $\times$ `7` models = **`420` classical test evaluations**).
  - **Quantum Models (Inference Only on Frozen Checkpoints + Validation-Frozen Policy Choices):**
    - Depolarizing sweep: `12` unique architectures evaluated per `(dataset, seed, 6 noise rates)` -> **`2,160` quantum checkpoint evaluations** mapping cleanly to all `12` non-redundant policies (`FixedDRQ_L1/2/4/6`, `NonEntanglingDRQ_Best`, `global_best_fixed`, `noise_unaware`, `rule_based`, `budget_constrained_val`, `unconstrained_val_tuned`, `objective_adaptive`, `estimated_noise_adaptive`) + `7` ablation variants.
    - Multi-channel sweep: `3` extra channels (`amplitude_damping`, `phase_damping`, `bit_flip`) $\times$ `3` rates $\times$ `30` jobs -> **`1,080` noisy evaluations**.
    - Hardware-inspired Qiskit Aer evaluation (`10` `breast_cancer` test splits, `114` samples $\times$ `3` frozen models at `1024` shots) -> **`30` Aer test evaluations**.
  - **Estimated Wall-Clock Execution Time (3 parallel workers, zero quantum training):** **`~8–14 minutes`** total (classical fits + noisy `default.mixed` inference + 10-seed Aer test pass + statistical/figure/table build).
  - **Remaining Blockers:** Only explicit **PI authorization** to unlock `X_test, y_test` (plus external IBM Quantum credentials remain optional/unavailable for physical QPU execution).

---

## 4. Approval Gate Status

**Status:** **STOPPED AT RESEARCHER APPROVAL CHECKPOINT.**  
No test predictions have been computed. Once you explicitly grant approval, I will execute Tasks 5–15 in one deterministic pass (`results_v3_1/final_test/`) and assemble `FINAL_SCIENTIFIC_EVIDENCE/` + `FINAL_SCIENTIFIC_EVIDENCE.zip`.
