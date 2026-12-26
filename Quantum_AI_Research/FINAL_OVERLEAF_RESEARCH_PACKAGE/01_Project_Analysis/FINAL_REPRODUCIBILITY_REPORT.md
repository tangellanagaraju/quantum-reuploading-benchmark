# Final Reproducibility & Software Engineering Verification Report

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Verification Date:** 2026-12-02  
**Freeze Manifest:** [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json)  
**Test Split Governance:** **LOCKED (`test_split_access = LOCKED_UNTIL_USER_APPROVAL`)**

---

## 1. Exact Compute Environment & Pinned Versions

- **OS & Architecture:** `Windows-11-10.0.26300-SP0` (`AMD64`)
- **Hardware:** `Intel64 Family 6 Model 142 Stepping 12, GenuineIntel` (`4` physical cores / `8` logical CPUs, `17.04 GB` RAM)
- **Parallel Execution Determinism:** `MAX_WORKERS=3` with single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`)
- **Python & Package Stack (Verified via Live Manifest & CLI):**
  `python 3.14.10`, `pennylane 0.45.1`, `pennylane-lightning 0.45.0`, `qiskit 2.6.2`, `qiskit-aer 0.18.4`, `torch 2.15.0`, `numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `optuna 5.1.0`, `pytest 9.2.0`, `ruff 0.17.6`.

---

## 2. Cryptographic & Independent Numerical Verification Ledger

| Reproducibility Check | Scope Checked | Result | Primary Evidence |
|---|---|---|---|
| **Automated Unit & Integration Test Suite** | `.venv\Scripts\pytest.exe tests/ -v` | **`270 passed, 1 warning in 71.40s (0:01:11)`** (`0` failed, `0` skipped) | [results_v2/phase13b_pytest_full.log](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v2/phase13b_pytest_full.log) + post-13E rerun |
| **Static Lint Check** | `.venv\Scripts\ruff.exe check src tests scripts` | **`All checks passed!`** (`0` errors) | CLI verified |
| **Canonical Resource Spec Parity** | `24 / 24` architectures (`2q/4q x L1..6 x {none,linear,circular}`) vs `qml.specs()` & Qiskit `qc.depth()-1` | **`24 / 24` exact match** | [CIRCUIT_RESOURCE_VERIFICATION.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/CIRCUIT_RESOURCE_VERIFICATION.csv) |
| **Critical File SHA-256 Hashes** | `19 / 19` frozen source & config files vs `FINAL_MODEL_MANIFEST.json` | **`19 / 19` match (`0` mismatches)** | [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json) |
| **Frozen Quantum Checkpoints SHA-256** | `360 / 360` `.npz` weight + `360 / 360` `.json` metadata files in `results_v3_1/checkpoints/` | **`360 / 360` match (`0` bad)** | [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json) |
| **Observation-Level Metric Recomputation** | `139,680` predictions across `2,160` validation conditions vs `full_candidate_results_v3_1.csv` | **`max_abs_discrepancy = 0.000e+00`** across all 8 metrics | [VALIDATION_PREDICTIONS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/VALIDATION_PREDICTIONS.csv), [INDEPENDENT_METRIC_VERIFICATION.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/INDEPENDENT_METRIC_VERIFICATION.csv) |
| **Statistical Recomputation** | All `144` paired rows vs `full_statistical_analysis_v3_1.csv` | **`max_delta <= 1.7347e-17`** (`mean_diff`, `ci95`, `dz`, `holm`, `bh`) | [INDEPENDENT_STATISTICAL_VERIFICATION.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/INDEPENDENT_STATISTICAL_VERIFICATION.md) |
| **Publication Table CSV Parity** | Tables `04, 06, 08, 10, 11, 12` `.csv` vs raw `v3_1` CSVs & `0` NaNs in all `12` `.tex` files | **`max_diff <= 2.22e-16`**, `0` NaN issues in `.tex` | [FINAL_FIGURE_TABLE_PROVENANCE.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_FIGURE_TABLE_PROVENANCE.csv) |
| **Bibliography Integrity** | `55` entries in `VERIFIED_REFERENCES.bib` vs `CITATION_CLAIM_MAPPING.csv` | **`55 / 55` unique balanced entries**, `0` missing keys | [VERIFIED_REFERENCES.bib](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/VERIFIED_REFERENCES.bib), [REFERENCE_METADATA_AUDIT.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/REFERENCE_METADATA_AUDIT.csv) |

---

## 3. Exact Reproduction Commands (Validation Scope — Preserving Test Lock)

```powershell
# 1. Verify software suite and canonical DAG resource accounting
.venv\Scripts\pytest.exe tests/ -v
.venv\Scripts\ruff.exe check src tests scripts

# 2. Reproduce full v3.1 10-seed validation sweep cleanly (test_split_access stays LOCKED)
# Note: Only run if clean re-execution is intended; existing results_v3_1/ is already frozen.
.venv\Scripts\python.exe scripts/run_full_revalidation_v3_1.py --confirm-run

# 3. Regenerate v3.1 statistics, 15 figure sets, and 12 CSV+LaTeX tables
.venv\Scripts\python.exe scripts/run_phase13c_analysis_tables_and_figures.py
```

---

## 4. Known Reproducibility Caveats Documented

1. **Timing Telemetry Caveat in `v3_1` BC Candidate Training:** Reused Phase 13B shards (`42, 123, 2024`) contain `3` host standby-dilated `L6_linear` durations (`4,686–4,770s`), while seeds (`7, 2025, 2026`) contain `28` reused partial `.npz` checkpoints with `train_time_s = 0.0s`. Genuine active-CPU 12-candidate training telemetry on the `4` complete seeds (`13, 99, 256, 512`) is `969.40 ± 218.64s` (median `908.19s`, matching `tab11` median).
2. **Held-Out Test Split Status:** Zero final test labels have been accessed (`test_split_accessed: false`). Final end-to-end generalization reproduction on `X_test, y_test` remains pending PI decision at the approval gate.
