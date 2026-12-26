# Protocol v3.2 Execution Plan & Computational Budget (`V3_2_EXPERIMENT_PLAN.md`)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Status:** **PREPARED ONLY — AWAITING RESEARCHER APPROVAL TO EXECUTE (`--confirm-run` Gated)**  
**Workstation Baseline:** `Windows 11`, `Intel64 Family 6 Model 142` (`4` physical / `8` logical CPUs), `17.04 GB` RAM, `MAX_WORKERS=3`, `OMP/MKL/OPENBLAS_NUM_THREADS=1`

---

## 1. Work Completed Already Under `v3.2` (Zero Cost / Pre-Approval Safe)

1. Verified UCI Banknote Authentication dataset provenance & downloaded raw data to [data/raw/data_banknote_authentication.txt](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/data/raw/data_banknote_authentication.txt) (`1,372 -> 1,348` deduplicated rows, `4` features, `0` nulls, SHA-256 verified, `0` prior project exposure).
2. Implemented and unit-tested deduplicated, test-locked Banknote loader ([src/datasets/banknote_v3_2.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/datasets/banknote_v3_2.py)) and fold-local `Pipeline` classical suite ([src/classical_models/v3_2_pipelines.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/classical_models/v3_2_pipelines.py)) via [tests/test_protocol_v3_2.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/tests/test_protocol_v3_2.py) (`3/3 passed`, `ruff` 0 errors).
3. Regenerated corrected overhead summaries and Figure 15 cleanly under `results_v3_2/` ([scripts/regenerate_v3_2_overhead_fig15.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/scripts/regenerate_v3_2_overhead_fig15.py)) without mutating `results_v3_1/`:
   - `results_v3_2/tables/tab11_interrupted_timing_audit_v3_2.{csv,tex}`
   - `results_v3_2/tables/tab11_computational_overhead_v3_2.{csv,tex}`
   - `results_v3_2/figures/fig15_computational_overhead_analysis_v3_2.{pdf,svg,png}`

---

## 2. Pending `v3.2` Experimental Execution Stages (Gated Behind Approval)

| Stage | Scope & Output Under `results_v3_2/` | Scaling Basis from Verified `v3_1` / `v3_2` Measurements | Estimated Wall-Clock Time (`MAX_WORKERS=3`) |
|---|---|---|---:|
| **Stage A: Upgraded Classical `Pipeline` Suite (`4` Datasets)** | Run `7` fold-local `Pipeline` models across `breast_cancer` (`Full` + `Reduced`), `moons`, `circles`, and `banknote_authentication` (`10` seeds $\times$ `5` dataset-feature configs = `350` classical rows; zero test access on validation run). | Measured `~15s` for `3` smoke trials -> `~25–40s` per full `20`-trial seed across `5` models $\div 3$ workers (`50` configs). | **`8 – 14 min`** |
| **Stage B: `banknote_authentication` 4-Qubit Clean Quantum Candidate Pool** | Train `12` candidates ($L \in \{1..6\} \times \{\text{none,linear,circular}\}$) on `808` train rows $\times$ `10` seeds = `120` frozen Banknote checkpoints (`results_v3_2/checkpoints/`). | Verified `v3_1` clean 4-qubit `breast_cancer` (`341` train rows) active mean = `969.40s` / median `908.19s` per seed. Scaled by `808 / 341 = 2.370x` -> `~38.3 min` sequential/seed $\times 10 \div 3$ workers. | **`115 – 140 min`** *(~1.9–2.3 hr)* |
| **Stage C: `banknote_authentication` Mixed-State Noisy Validation & Extra Channels** | Evaluate `120` Banknote checkpoints across `6` depolarizing rates (`270` val samples) + `3` extra channels $\times$ `3` rates + `11` non-redundant policies & `7` ablations (`results_v3_2/`). | Verified `v3_1` BC noisy eval (`114` val samples, `6` rates) = `22.54s` x `6` = `135s`/seed. Scaled by `270 / 114 = 2.368x` -> `~320s` depol + `~480s` multi-channel per seed $\div 3$ workers. | **`40 – 50 min`** |
| **Stage D: `banknote_authentication` Aer Hardware-Inspired Check + `v3_2` Stats/Figs** | `10` seeds $\times$ `3` models (`FixedDRQ_L2`, `FixedDRQ_L4`, `objective_adaptive`) on `270` Banknote val samples (`1024` shots) + Nadeau–Bengio & confirmatory stats + `v3_2` tables/figures. | `v3_1` BC Aer (`114` samples) scaled `2.37x` across `3` workers + Matplotlib/CSV generation. | **`6 – 10 min`** |
| **Stage E (Separate Test Gate): Final Held-Out Test Pass Across All `4` Datasets** | **Strictly separate final approval:** Load all `480` frozen checkpoints (`360` `v3_1` + `120` Banknote) + fit classical `Pipeline` baselines -> single inference pass on `X_test, y_test` (`breast_cancer`, `moons`, `circles`, `banknote_authentication`). | Classical test fits (`~10 min`) + `default.mixed` test inference (`~15–20 min`) + 10-seed Aer test (`~8 min`). **Zero quantum retraining.** | **`~30 – 40 min`** *(Separate Step After Validation Review)* |

**Total Estimated Wall Time for Validation Extension (`Stages A–D`, Test Still Locked):** **`~169 – 214 minutes` (`~2.8 – 3.6 hours`)**  
*(Alternative: Running **Stage A** classical upgrades + **Banknote Stage B–D** with `L6_circular` pre-skipped as infeasible saves ~15–20 min -> `~2.5–3.2 hours`; or running **Stage A classical-only** first takes `~8–14 minutes`!)*
