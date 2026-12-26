# Experiment Execution Status Audit Report (Phase 13B)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-01  
**Audit Scope:** Task 1 — Non-destructive inspection of `results_v2/full/`, logs, running processes, completed jobs, interrupted jobs, and remaining jobs.

---

## 1. Process & State Determination

- **Current Process Status:** **INTERRUPTED / STOPPED (Zero Active Background Processes Running).**
  - Checked OS process table (`psutil.process_iter`) for `run_full_revalidation_v2`: **0 running workers**.
  - Checked `results_v2/full/` for incomplete `.tmp` shard writes: **`[]` (0 corrupt/partial shard files)**.
  - Root cause of interruption: Background task `task-6086` was cleanly terminated by the system when Phase 13B review instructions arrived; earlier host idle/sleep had also dilated wall-clock elapsed time on three `L6_linear` candidates (`~4686–4769s` wall time including host sleep).
- **Held-Out Test Split Integrity:** Strictly **LOCKED** (`0` test partition reads/evaluations across all logs and checkpoints).

---

## 2. Exact Asset Inventory Under `results_v2/full/`

- **Bell-State Noise Probe (`results_v2/full/full_bell_probe_results.csv`):** **COMPLETED** (`72 / 72` rows covering `4` channels $\times$ `6` noise rates $\times$ `{None, 1024, 4096}` shots).
- **Completed `(dataset, seed)` Shards (`results_v2/full/shards/`):** **`4 / 30` completed:**
  1. `breast_cancer_seed42.json` (`12/12` candidate checkpoints + classical + policy rows, wall time logged `5859.3s` incl. sleep)
  2. `breast_cancer_seed123.json` (`12/12` candidate checkpoints + rows, `5968.6s` incl. sleep)
  3. `breast_cancer_seed2024.json` (`12/12` candidate checkpoints + rows, `5949.4s` incl. sleep)
  4. `moons_seed42.json` (`12/12` candidate checkpoints + rows, active wall time `190.862s`)
- **Partially Completed `(dataset, seed)` Checkpoints (`76 / 360` total `.npz` checkpoints saved cleanly):**
  - `breast_cancer_seed42`: `12 / 12` (shard complete)
  - `breast_cancer_seed123`: `12 / 12` (shard complete)
  - `breast_cancer_seed2024`: `12 / 12` (shard complete)
  - `breast_cancer_seed2025`: **`10 / 12`** (completed `L1_*`, `L2_*`, `L4_*`, `L6_none`; interrupted before `L6_linear`, `L6_circular`)
  - `breast_cancer_seed2026`: **`9 / 12`** (completed `L1_*`, `L2_*`, `L4_*`; interrupted before `L6_*`)
  - `breast_cancer_seed7`: **`9 / 12`** (completed `L1_*`, `L2_*`, `L4_*`; interrupted before `L6_*`)
  - `moons_seed42`: `12 / 12` (shard complete)
- **Unstarted `(dataset, seed)` Jobs (`23 / 30` not started + `3` interrupted `L6` remainders + `10` hardware Aer jobs):**
  - `breast_cancer`: seeds `[99, 256, 512, 13]` completely unstarted (`48` circuits) + `8` remaining `L6` models across seeds `[2025, 2026, 7]`
  - `moons`: `9` seeds unstarted (`[123, 2024, 2025, 2026, 7, 13, 99, 256, 512]`, `108` circuits)
  - `circles`: `10` seeds unstarted (`120` circuits)
  - `full_hardware_inspired_results.csv`: **0 / 10 seeds run** (not reached before interruption; depends on shard aggregation).
- **Aggregated Full CSVs (`full_classical_baselines.csv`, `full_policy_comparison.csv`, etc.):** Not yet written (`run_full_revalidation_v2.py` Step `[3/4]` was not reached).

---

## 3. Preserved Logs & Non-Duplication Guarantee

All existing files in `results_v2/full/`, `results_v2/full/logs/full_revalidation.log` (`75` lines), `results_v2/pilot/`, and `results/` are preserved completely untouched. No duplicate full-sweep processes were launched during Phase 13B.
