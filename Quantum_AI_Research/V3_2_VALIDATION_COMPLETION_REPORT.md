# Protocol v3.2 Validation Execution Completion Report (`V3_2_VALIDATION_COMPLETION_REPORT.md`)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Execution Date:** 2026-12-02 to 2026-12-03  
**Held-Out Test Partition State:** **STRICTLY LOCKED (`test_split_accessed = false`, `test_split_access = LOCKED_UNTIL_USER_APPROVAL`)**  
**Physical IBM Quantum Execution:** **EXCLUDED** (Aer density-matrix hardware-inspired simulation only)

---

## 1. Executive Summary of Protocol v3.2 Execution (Stages A–D)

All researcher-authorized Protocol `v3.2` validation experiments (`Stages A–D`) have completed cleanly and been independently verified without touching any held-out test partition (`X_test, y_test`) and without altering any preserved Protocol `v3.1` archive files:

- **Stage A — Upgraded Fold-Local `Pipeline` Classical Baselines (`4` Datasets $\times$ `10` Seeds):** Completed `40 / 40` shards, writing **`350`** validation rows across `banknote_authentication`, `breast_cancer` (`Full_Features` + `Reduced_Features`), `moons`, and `circles` into [v3_2_classical_baselines.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/v3_2_classical_baselines.csv) using `sklearn.pipeline.Pipeline` fold-local scaling/PCA + 20-trial $\times$ 5-fold Optuna CV.
- **Stage B — Untouched Banknote Authentication 4-Qubit Quantum Candidate Training (`10` Seeds $\times$ `12` Architectures):** Trained **`120`** fresh 4-qubit DRQ models (`depths [1, 2, 4, 6]`, `entanglement in {none, linear, circular}`, `808 train / 270 val`, zero prior exposure, zero cross-split duplicate leakage), saving `.npz` weights and `.json` metadata under `results_v3_2/checkpoints/` and digesting them in [V3_2_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/V3_2_MODEL_MANIFEST.json).
- **Stage C — Banknote Noisy Validation, Policy Selection, Multi-Channel Robustness & Ablations:** Evaluated all `120` Banknote models across `6` depolarizing noise rates (`[0.000, 0.001, 0.005, 0.010, 0.020, 0.050]`; `720` candidate rows), `11` non-redundant selection policies excluding duplicate `estimated_noise_adaptive` (`660` policy rows), `7` penalty/constraint ablations (`420` ablation rows), and `3` additional noise channels (`amplitude_damping`, `phase_damping`, `bit_flip` at `[0.005, 0.020, 0.050]`, retaining Bell-probe `estimated_rule_based` separately; `540` rows).
- **Stage D — Hardware-Inspired Qiskit Aer Simulation, Independent Audit & Publication Assets:**
  - Completed `10 / 10` Banknote hardware-inspired Aer density-matrix validation shards (`270` validation samples $\times$ `10` seeds $\times$ `3` architectures = `30` rows in [v3_2_banknote_hardware_inspired.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/v3_2_banknote_hardware_inspired.csv)).
  - Re-loaded all `120` Banknote checkpoints independently across all `6` noise rates (`194,400` observation-level predictions saved in `results_v3_2/v3_2_banknote_validation_predictions.csv`), matching all `720` candidate metrics to **`max_abs_discrepancy = 0.000e+00`** ([v3_2_independent_metric_verification.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/v3_2_independent_metric_verification.csv)).
  - Verified canonical ASAP DAG circuit depth, CNOT gates, total gates, and trainable parameters across all `12` 4-qubit Banknote architectures with **`0` mismatches** ([v3_2_resource_verification.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/v3_2_resource_verification.csv)).
  - Independently cross-checked all `168` statistical test rows in [v3_2_statistical_analysis.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/statistics/v3_2_statistical_analysis.csv) with **`max_delta = 2.220e-16`**.
  - Generated **`24`** tables (`12` `.csv` + `12` `.tex`) under `results_v3_2/tables/` and **`33`** publication figures (`11` stems $\times$ `.png/.pdf/.svg`) under `results_v3_2/figures/`.

---

## 2. Telemetry, System Resource Monitoring & Standby Timing Audit

From [v3_2_execution_metadata.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/logs/v3_2_execution_metadata.json) and [v3_2_execution.log](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/logs/v3_2_execution.log):

- **Runner Configuration:** `workers = 3`, single-thread BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`).
- **Peak Memory Usage:** `11.326 GB / 15.87 GB` (`71.4%`), zero out-of-memory events or shard crashes.
- **Total Elapsed Wall Clock (`Stages A–D`):** `51,956.88s` (`865.95 min`), which includes host standby pauses during unattended periods.
- **Transparent Separation of Standby-Dilated Wall Timers (zero impact on weights/metrics):**
  - **Stage A (`40` classical shards):**
    - `banknote_authentication` (`n=10`): `min = 80.55s`, `median = 98.71s`, `mean = 99.73s`, `max = 120.37s` (all clean).
    - `moons` (`n=10`): `min = 66.20s`, `median = 86.00s`, `mean = 83.44s`, `max = 99.68s` (all clean).
    - `circles` (`n=10`): `min = 64.83s`, `median = 78.56s`, `mean = 77.68s`, `max = 96.39s` (all clean).
    - `breast_cancer` (`n=10`): `min = 97.70s`, `median = 216.49s`, `mean = 789.75s`, `max = 2244.43s`; **`3` seeds (`2025: 2209.28s`, `2026: 2211.81s`, `7: 2244.43s`) captured a ~35-minute host pause** while the remaining `7` active-CPU shards finished in `97.70–225s`.
  - **Stage B Banknote Library Training (`tab11_v3_2_banknote_timing_audit.csv`):**
    - **`clean_active_cpu` (`n = 7` seeds: `7, 13, 99, 256, 512, 2025, 2026`):** `library_train_mean = 2,442.14 ± 537.72s` (`median = 2,355.00s`, range `1,441.16–3,005.68s`), matching full B+C shard wall time `2,681.31–3,511.91s`.
    - **`interrupted_sleep_dilated` (`n = 3` seeds: `42, 123, 2024`):** Overnight host standby between `22:02` and `06:03` dilated in-flight `L2` timers by ~`28,800s`, producing library sums `30,674.78–37,676.60s` (`mean = 33,077.67s`, `median = 30,881.64s`). Updated `tab11_v3_2_all_datasets_overhead` and `fig15_v3_2_all_datasets_overhead` isolate these sleep-dilated outliers strictly from clean active-CPU medians.

---

## 3. Preserved v3.1 & Pre-Test Freeze Integrity

- **Preserved `results_v3_1/` Audit vs [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json):**
  - `360 / 360` frozen `v3_1` checkpoint `.npz` SHA-256 digests: **`0` mismatches**.
  - `19 / 19` frozen critical code/config SHA-256 digests: **`0` mismatches**.
- **Combined Checkpoint Inventory ([V3_2_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/V3_2_MODEL_MANIFEST.json)):** `360` (`v3_1`) + `120` (`v3_2` Banknote) = **`480`** immutable trained quantum checkpoints prior to any Stage E held-out test access.
