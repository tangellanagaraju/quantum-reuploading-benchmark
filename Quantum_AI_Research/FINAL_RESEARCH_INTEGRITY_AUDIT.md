# FINAL RESEARCH INTEGRITY AUDIT (`FINAL_RESEARCH_INTEGRITY_AUDIT.md`)

**Project:** *Resource-Constrained Architecture Selection for Quantum Data Re-Uploading Classifiers: A Noise-Robustness Benchmarking Study*  
**Protocol State:** Frozen Protocol `v3.2`, Stage E Completed Once, Phase 14.8 Methodology Figures Regenerated  
**Audit Date:** 2026-12-07

---

## 1. Cryptographic & Non-Interference Verification Summary

| Verification Axis | Verified Scope | Result | Authoritative Evidence |
|---|---|---|---|
| **Frozen Quantum Checkpoints** | `360` `results_v3_1` + `120` `results_v3_2` Banknote `.npz` models | **`480 / 480` SHA-256 matched (`0` mismatches)** | [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json), [V3_2_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/V3_2_MODEL_MANIFEST.json) |
| **Critical Source & Config Integrity** | Core training, optimization, resource accounting, datasets, `protocol_v3_2` | **`19 / 19` SHA-256 matched (`0` mismatches)** | [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json), [pretest_verification_report.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/pretest_verification_report.json) |
| **Dataset Partition Hashing** | `30` `v3_1` train+val partitions + `10` Banknote deduplicated partitions | **`40 / 40` verified (`0` cross-split leaks)** | [pretest_verification_report.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/pretest_verification_report.json), [DATASET_SPLIT_OVERLAP_MATRIX.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/DATASET_SPLIT_OVERLAP_MATRIX.csv) |
| **Stage A Classical Pipelines** | `350` fold-local `sklearn.pipeline.Pipeline` models (`20` Optuna trials $\times$ `5`-fold inner CV) | **`350 / 350` reproduced (`max_delta = 0.0`)** | [FINAL_CLASSICAL_BASELINE_RESULTS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_CLASSICAL_BASELINE_RESULTS.csv), [stage_e_execution_metadata.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/logs/stage_e_execution_metadata.json) |
| **Prediction-Level Parity** | `875,660` Stage E test predictions across `7,200` quantum + `350` classical evaluations | **`max_abs_discrepancy = 0.000e+00`** | [FINAL_TEST_PREDICTIONS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_TEST_PREDICTIONS.csv), [stage_e_independent_metric_verification.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/stage_e_independent_metric_verification.csv) |
| **Statistical Recomputation** | All `168` paired tests (Wilcoxon, paired bootstrap, Cohen's $d_z$, rank-biserial, NB corrected $t$, Holm/BH) | **`max_delta = 0.000e+00`** | [stage_e_statistical_analysis.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/statistics/stage_e_statistical_analysis.csv), [STAGE_E_COMPLETION_REPORT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/STAGE_E_COMPLETION_REPORT.md) |
| **Phase 14.8 Figure Preservation** | Original figures vs. regenerated vector PDFs & 600 DPI PNGs | **`24 / 24` backed-up originals unchanged** | [figures_backup_pre_phase14_8/](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/figures_backup_pre_phase14_8/), [PHASE_14_8_FIGURE_VERIFICATION_REPORT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/PHASE_14_8_FIGURE_VERIFICATION_REPORT.md) |

---

## 2. Scientific & Methodological Domain Audits

### 2.1 Historical Test Exposure & Dataset Regime Integrity
- **Banknote Authentication (`N = 1,348`):** Sourced from UCI ML Repository ID 267 (CC BY 4.0); `24` exact duplicates removed **prior** to stratified `60/20/20` (`808 / 270 / 270`) partitioning (`0` cross-split duplicates; `0` historical Phase 1–13E exposure). Governed under repeated-holdout statistical inference with Nadeau–Bengio correction (`variance_factor = 0.4342`).
- **Two Moons & Concentric Circles (`N = 200` each):** Independent `make_moons` / `make_circles` draws per seed (`120 / 40 / 40`); `0 / 60` Phase 4 test overlap across all 10 seeds (`circles` has `1` incidental training-set coordinate match `(-0.7059, 0.6037)` at `seed=42` `train` index 70 vs Phase 4 non-test index 11; zero validation or test overlap). Primary confirmatory synthetic benchmark (`n = 10` i.i.d. realizations).
- **Breast Cancer Wisconsin (`N = 569`):** Disclosed unconditionally as **exploratory historical fixed-corpus**. Historical Phase 4 `seed=42` touched `114` test indices; `v3_1` / `Stage E` `seed=42` overlaps **`50 / 114` (`43.86%`)** in `test` and **`64 / 114` (`56.14%`)** in `val`, while the remaining `9` seeds overlap `13–25 / 114` (`11.40%–21.93%`) in `test` ([DATASET_SPLIT_OVERLAP_MATRIX.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/DATASET_SPLIT_OVERLAP_MATRIX.csv)). Never cited as uncontaminated.

### 2.2 Quantum Circuit Implementation vs. Mathematical Formulation
Inspected directly in [src/adaptive_circuits/adaptive_qnn.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/adaptive_circuits/adaptive_qnn.py):
- **Re-uploading & Parameterization:** `4` wires (or `2` wires for 2D synthetic tasks), `RX(alpha * x_i + theta[l, i, 0])`, `RY(alpha * x_i + theta[l, i, 1])`, `RZ(theta[l, i, 2])`, with cyclic feature mapping `i % x_dim` and `alpha = 1.0` across all clean-trained frozen checkpoints.
- **Entangling Stage:** `none` (0 CNOTs), `linear` (`q_i -> q_{i+1}`, `3` CNOTs/layer for `n_q=4`), `circular` (`+ q_{n_q-1} -> q_0`, `4` CNOTs/layer for `n_q=4`).
- **Readout & Probability Calibration:** $\tilde{w}_i = |w_i| / (\sum_j |w_j| + 10^{-8})$, logit $\eta(x) = 3(\sum_i \tilde{w}_i \langle Z_i \rangle + b)$, sigmoid probability clipped to `[-15, 15]`, Adam BCE optimization on clean statevectors.

### 2.3 Canonical Resource Accounting & Architecture Selection Logic
Inspected directly in [src/optimization/resource_optimizer.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/optimization/resource_optimizer.py) and [src/optimization/controller.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/optimization/controller.py):
- **ASAP DAG Depth:** `3L` (`none`), `1 + 5L` (`linear`, `n_q=4`), `7L` (`circular`, `n_q=4`). Protocol `v3.2` budget (`n_q<=4, D<=35, G_2Q<=24, G_tot<=100, P<=80`) deterministically excludes `L6_circular` at `4` qubits ($D=42 > 35$).
- **Scalarized Selection Objective:** Primary policy `objective_adaptive` evaluates $J(a,p) = L_{\text{val}}(p) + 0.15 G_{\text{norm}} + 0.10 D_{\text{norm}} + 0.20 R(a,p)$ using **noisy validation losses $L_{\text{val}}(p)$ directly** (no scalar Bell-probe proxy inside $J$) and ranks deterministically via tuple `(J, L_val(p), G_2Q, D, arch_id)`. This is scalarized single-objective constrained optimization, not Pareto frontier search.
- **Redundant Policy Removal & Negative Finding Preservation:** `estimated_noise_adaptive` was audited and removed from primary tables due to `100%` selection identity with `objective_adaptive`. Negative findings—specifically `objective_adaptive` over-pruning essential CNOTs on Banknote (`-0.0825` F1 at `p=0.01–0.02`, NB $p_{\text{Holm}} \le 0.0052$) and Two Moons (`-0.0752` F1 at `p=0.05`, $p_{\text{Holm}} = 0.0234$)—are preserved transparently.

### 2.4 Hardware Scope, Timing Telemetry & References
- **No Physical IBM QPU Validation:** Hardware-inspired experiments ([stage_e_hardware_inspired_test.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/stage_e_hardware_inspired_test.csv)) strictly run Qiskit Aer `density_matrix` simulations with assumed transmon noise constants (`T1=50us, T2=70us, 1q=35ns, CX=300ns, p_cx=0.010, ro=0.015`, `shots=1024`).
- **Standby Timing Segregation:** Standby/sleep-dilated shards (`3` Banknote seeds at `33,077.67 s` mean; `3` Breast Cancer seeds at `5,777.90 s` mean + `3` zero-timer reused shards) are segregated from clean active-CPU medians (`2,355.00 s` Banknote; `908.19 s` Breast Cancer) in [tab11_final_computational_overhead.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/tables/tab11_final_computational_overhead.csv).
- **Bibliography Integrity:** Live cross-verification for [VERIFIED_REFERENCES_FINAL.bib](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/VERIFIED_REFERENCES_FINAL.bib) caught and fixed a 1-digit DOI typo in `Sannia2024Dissipation` (`...00876-5` -> `10.1038/s41534-024-00875-0`), upgraded `Li2026NAQAS` to published *Physical Review A* `10.1103/bbx6-my38`, and added `9` software/dataset/statistical citations (`64` verified entries total).
