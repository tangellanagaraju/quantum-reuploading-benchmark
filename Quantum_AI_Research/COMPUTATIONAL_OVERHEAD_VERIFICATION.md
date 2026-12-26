# Computational Overhead & Hardware Timing Verification (Phase 13E — Priority 6)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Audit Date:** 2026-12-02  
**Inspected Files:**  
- [results_v3_1/tables/tab11_computational_overhead.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_1/tables/tab11_computational_overhead.csv)  
- [results_v3_1/logs/v3_1_execution_metadata.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_1/logs/v3_1_execution_metadata.json)  
- [COMPUTATIONAL_OVERHEAD_RESULTS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/COMPUTATIONAL_OVERHEAD_RESULTS.csv)

---

## 1. Exact Verified Hardware & Execution Environment

Queried directly on the execution workstation via Python (`platform`, `psutil`):
- **Operating System:** `Windows-11-10.0.26300-SP0` (`AMD64`)
- **Processor:** `Intel64 Family 6 Model 142 Stepping 12, GenuineIntel` (`4` physical cores / `8` logical CPUs)
- **System RAM:** `17.04 GB`
- **Concurrency Settings (`run_full_revalidation_v3_1.py`):** `MAX_WORKERS = 3`, with single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`) to prevent worker oversubscription during PennyLane `default.qubit`/`default.mixed` simulation.
- **Software Versions (Verified Live):** `python 3.14.10`, `pennylane 0.45.1`, `pennylane-lightning 0.45.0`, `qiskit 2.6.2`, `qiskit-aer 0.18.4`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `torch 2.15.0`.
- **Total Wall-Clock Execution Time (`v3_1` Full Validation Sweep):** `3,308.71 s` (`55.15 min`) across `30 / 30` shards (`breast_cancer`, `moons`, `circles` $\times$ `10` seeds).

---

## 2. Root Cause of Candidate Training Time Variability (`3.12x` Skew Found)

Inspection of `results_v3_1/full_candidate_results_v3_1.csv` (`noise_rate=0.0` training records) and `tab11_computational_overhead.csv` reveals **why `breast_cancer` candidate library training times exhibit extreme right skew** (`mean = 2,235.25 s`, `SD = 2,462.01 s`, vs. `median = 908.19 s`):

| Dataset & Seed Subset | Exact `L6_linear` / Library Sum Timings (`train_time_s`) | Summary Stats (12-Candidate Library Sum) | Explanation |
|---|---|---|---|
| **`breast_cancer` Reused Sleep-Dilated Shards (`n=3`: seeds `42, 123, 2024`)** | `L6_linear` alone recorded **`4,686.45 s` (seed `42`)**, **`4,769.80 s` (seed `123`)**, **`4,763.98 s` (seed `2024`)**; weight source = `verified_reused:full`. | Mean **`5,777.90 s`** (`[5698.04, 5828.28, 5807.38]`) | **Host sleep/standby dilation inherited from prior Phase 13B `results_v2/full/shards/` checkpoints.** Monotonic/wall timers spanned a host standby pause (~78 min). |
| **`breast_cancer` Fresh / Non-Standby Clean Seeds (`n=4`: `13, 99, 256, 512`)** | All `12/12` candidates recorded genuine active CPU timers (excluding `28` partial `t=0.0s` weights in `7, 2025, 2026`). | **Mean `969.40 ± 218.64 s`**, **Median `908.19 s`**, Range `[777.68 s, 1,283.53 s]` | True active 12-candidate CPU wall-clock execution time under 3-worker CPU contention (early stopping at epochs $\le 25$). Note seeds `7, 2025, 2026` reused `9–10` partial Phase 13B weights with missing `.json` timers (`t=0.0s`, `277.7–464.0s` sum). |
| **`breast_cancer` Combined (`n=10` in `tab11`)** | Skewed by the 3 reused outlier shards. | Mean `2,235.25 s`, **Median `908.19 s`**, IQR `4,051.98 s` | **Defect in `fig15_computational_overhead_analysis`:** `fig15` plotted `.mean()` (`2,235.25 s`), exaggerating BC training overhead by **`3.12x`** over the non-sleep-dilated mean! |
| **`circles` (`n=10`, all fresh `trained_fresh_v3_1`)** | Low variance across 2-qubit runs. | Mean `194.78 ± 6.84 s`, Median `197.46 s`, IQR `9.04 s`, Range `[182.11 s, 201.64 s]` | Homogeneous fresh execution on 2 qubits (`200` samples). |
| **`moons` (`n=10`, 8 fresh + 2 clean reused `42, 123`)** | Moderate early-stopping + 3-worker load variance. | Mean `235.04 ± 94.09 s`, Median `219.22 s`, IQR `59.64 s`, Range `[100.38 s, 416.28 s]` | Normal epoch/worker variance without standby inflation. |

---

## 3. Authentic Overhead Decomposition & Strict Reporting Rules

From `results_v3_1/tables/tab11_computational_overhead.csv` (using **median** on `breast_cancer` and distinguishing amortized library cost vs. deployment inference):

| Cost Component (`breast_cancer`, `n=10`, 4 qubits) | `FixedDRQ_L4` Baseline | `objective_adaptive` (NA-ADR-HQNN) | Required Narrative Distinction |
|---|---:|---:|---|
| **Offline Library Training (Median across 10 seeds)** | `107.39 s` (`1` candidate) | **`908.19 s`** *(fresh `n=7` median `777.68 s`)* (`12` candidates trained, `11` feasible) | **NA-ADR-HQNN is `~7–8.5x` more expensive offline** to train the candidate library than a single pre-fixed `FixedDRQ_L4` circuit. |
| **Noisy Mixed-State Validation Eval Time** | `0.0 s` | `21.69 s` per noise rate (`default.mixed`) | Additional simulation cost for noisy validation loss evaluation. |
| **Controller Selection Time** | `0.0 s` | `21.69 s` (noisy eval + `~0.002 s` Python sort/argmin) | Deterministic ranking itself takes milliseconds once validation losses are evaluated. |
| **Bell-State Probe Overhead** | `0.0 s` | `0.0176 s` (`0.0 s` for `objective_adaptive`; only logged in `estimated_noise_adaptive` / `estimated_rule_based`) | Negligible 2-qubit probe runtime, **unused** by `objective_adaptive`. |
| **Selected Circuit Validation Inference (`114` samples, noisy `default.mixed`)** | `2.429 s` (`12` CNOTs, depth `21`) | **`0.425 s`** (`0.5` mean CNOTs, depth `6.72`) | **`5.72x` classical density-matrix inference speedup** after pruning; on real NISQ QPUs, this represents reduced logical/transpiled CNOT & depth exposure—not measured wall-clock QPU speedup. |

**Mandatory Safeguards:**
1. Report **`median = 908.19 s`** (which equals both the 10-seed `tab11` median AND the `n=4` uncorrupted active-CPU median of seeds `13, 99, 256, 512`, `mean = 969.40 s`), flagging `fig15`'s `2,235.25 s` mean as sleep-dilated by `3` reused Phase 13B shards (`42, 123, 2024`) and noting `28` `t=0.0s` partial-weight entries in seeds `7, 2025, 2026`.
2. Never use physical QPU latency/queue-time speedups; all timings measure PennyLane CPU simulator runtime on a 4-core/8-thread workstation (`MAX_WORKERS=3`).
