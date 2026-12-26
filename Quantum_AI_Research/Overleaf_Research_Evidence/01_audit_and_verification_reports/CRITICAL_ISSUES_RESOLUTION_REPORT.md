# Critical Issues Resolution Report (Phase 13A)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Audit Date:** 2026-12-01  
**Baseline Backup:** `backups/pre_correction_v1/`  
**Submission & Final Test Gate:** **SUSPENDED / LOCKED UNTIL EXPLICIT USER APPROVAL** (`configs/revised_protocol_v3.yaml` -> `test_split_access: LOCKED_UNTIL_USER_APPROVAL`)

---

## Executive Summary of Mandatory Verification Checks

| Verification Domain | Summary of Verified Findings | Current Status |
|---|---|---|
| **Quantum Automatic Differentiation** | Replaced `dev.short_name` (`None` in PennyLane 0.45.1) with `dev.name`, removed `float(weights[...])` barriers inside QNodes, and enabled `pennylane.numpy` `requires_grad=True` with `backprop` (`interface="autograd"`). Central finite-difference vs `qml.grad` agreement verified in `test_autodiff_vs_finite_difference_agreement` (`rtol=1e-3, atol=1e-4`). | **VERIFIED** (Core `src/` + `v2` pilot pipeline); Legacy v1 scripts isolated in `scripts/` |
| **Nonzero Gradients & Parameter Updates** | All gradients verified finite and nonzero (`||g_ad|| > 1e-4`); parameter norm shifts, loss decreases, and >90% toy overfitting verified across `NoiseAwareAdaptiveDRQ`, `VariationalQuantumClassifier`, `ConfigurableQNN`, `train_drq`, `train_hybrid_qnn`, and `train_adaptive_drq`. | **VERIFIED** |
| **Classification Loss & Label Mapping** | Unified convention `y in {0, 1}` mapped to `y_pm in {-1, +1}` with smooth binary cross-entropy `logaddexp(0, -y_pm * scale * (ev + bias))` and positive prediction `sigmoid(scale * (ev + bias)) >= 0.5` (`y=1` corresponds to positive logit). Legacy `< 0.0` inversion eliminated in `src/` and `v2` pipeline. | **VERIFIED** |
| **Adaptive Architecture Controller Integration** | Upgraded `NoiseAwareController` (`src/optimization/controller.py`) to search 12 independently trained candidates (`L in {1,2,4,6}` x `{none, linear, circular}`) across 5 policies (`objective_adaptive`, `rule_based`, `noise_unaware`, `resource_unaware`, `per_noise_val_tuned`). Logged all 80 pilot decisions (`results_v2/pilot/pilot_architecture_decisions.csv`). | **VERIFIED** (Pilot Verified) |
| **Statistical Interpretation & Effect-Size Direction** | Documented v1 inversion in `results/raw/hypothesis_test_results.json` (`mean_difference = -0.1056`, favoring `FixedDRQ` `0.8347` over `Adaptive` `0.729`, `wilcoxon_p = 0.0078`) and legacy `results/tables/statistical_test_results.csv` (all 6 rows `statistically_significant = False`). Implemented strict per-cell `(dataset, noise_rate)` paired analysis in `pilot_statistical_revalidation.csv` ($n=2$ exploratory only); full $n=10$ confirmatory sweep awaits user approval. | **PARTIAL** (v1 error diagnosed; pilot $n=2$ complete; full $n=10$ **PENDING** approval) |
| **Removal of Hardcoded Experimental Metrics** | Flagged legacy hardcoded values (`0.915` in `scripts/run_hardware_validation.py` L169–170; `0.742` / `L^*` rules in `scripts/build_phase11_manuscripts.py`). All `v2` outputs (`results_v2/pilot/*.csv`, figures, statistical CSV) are generated directly from live runs and saved `.npz`/`.json` checkpoints. Legacy manuscript builders remain suspended (`PENDING` full v2 rebuild or manual Overleaf authoring). | **PARTIAL** (v2 pipeline clean; legacy build scripts superseded/pending) |
| **Bell-State Noise Estimation Verification** | Implemented real 2-qubit mixed-state/shot Bell parity probe (`run_bell_state_noise_probe`) across 48 grid points (`depolarizing`, `amplitude_damping`, `phase_damping`, `bit_flip`). Proved channel non-identifiability (blind to pure phase damping `abs_estimation_error = 0.0500` at `p=0.050`; biased on amplitude damping `0.0325`). | **VERIFIED** (Negative/identifiability finding established) |
| **Hardware Simulation Consistency** | Eliminated random untrained weight evaluation and hardcoded `0.915` F1; loaded saved trained `.npz` checkpoints with `positive_on_nonnegative_z=True`, computed real Aer density-matrix state fidelity (`0.7994–0.9914`), and explicitly labeled parameters as **hardware-inspired open-system simulation** (assumed transmon parameters, not live IBM calibration). | **VERIFIED** (Pilot Hardware-Inspired Simulation) |
| **Data Leakage Verification** | Audited `src/preprocessing/data_loader.py` (Scaler & PCA fitted strictly on `X_train` only) and `tests/test_data_loader.py` (all 5 datasets checked for train span `[0, pi]`, non-overlapping seed splits, `encode_for_qnn` bounds). All `v2` pilot runs use train/val only (`test_split_accessed: false`). | **VERIFIED** |
| **Full Test Suite Execution Output** | Ran `.venv\Scripts\python.exe -m pytest tests/ -v` cleanly after final edits: **`244 passed, 1 warning in 105.08s (0:01:45)`** (log saved to `results_v2/pilot/logs/pytest_full_regression.log`). `ruff check` passed with 0 errors. | **VERIFIED** |
| **Protocol Revision Status** | Froze Revised Protocol v3.0 in `configs/revised_protocol_v3.yaml` and `REVISED_EXPERIMENTAL_PROTOCOL.md` (with `test_split_access: LOCKED_UNTIL_USER_APPROVAL`). | **VERIFIED** |
| **Manuscript Consistency Status** | Pre-correction manuscripts (`research_paper/final_manuscript/`, `research_paper/final_latex/`) retain v1 hardcoded/contradictory claims and `IEEEtran` formatting and remain **SUSPENDED**. User is drafting the updated manuscript in Overleaf using verified `Overleaf_Research_Evidence/` exports; full automated manuscript regeneration (`CORR-11..14`) remains **PENDING** full 10-seed & final test approval. | **PENDING** (Pre-correction drafts quarantined) |

---

## Detailed Correction-by-Correction Register (`CORR-01` to `CORR-16`)

### CORR-01 — Preserve Existing Research & Audit Tracker
1. **Issue identifier:** `CORR-01`
2. **Original scientific or implementation problem:** Risk of overwriting original v1 raw outputs, configs, code, or manuscripts during urgent remediation, destroying audit traceability.
3. **Severity:** Critical
4. **Affected source files:** Entire v1 repository snapshotted to `backups/pre_correction_v1/`; tracker created at `CORRECTION_TASK_TRACKER.md`.
5. **Original implementation:** No isolated correction archive or correction issue tracker existed prior to Phase 13A.
6. **Corrected implementation:** Created full versioned snapshot `backups/pre_correction_v1/` (`configs`, `docs`, `experiments`, `literature_review`, `research_paper`, `results`, `scripts`, `src`, `tests`) plus `CORRECTION_TASK_TRACKER.md`, isolating all new experimental outputs into `results_v2/`.
7. **Verification command:** `Get-ChildItem -Path backups/pre_correction_v1 -Directory`
8. **Actual execution output:** Returned `configs, docs, experiments, literature_review, research_paper, results, scripts, src, tests`. Original `results/raw/hypothesis_test_results.json` and `results/tables/*.csv` verified intact.
9. **Relevant experimental evidence:** Unmodified pre-correction files (`results/raw/hypothesis_test_results.json`, `results/tables/simulator_hardware_comparison.csv`) preserved for side-by-side audit.
10. **Remaining limitations:** None for archival preservation.
11. **Status:** **VERIFIED**
12. **Required next action:** None. Maintain `backups/pre_correction_v1/` read-only.

---

### CORR-02 — Fix Quantum Model Automatic Differentiation, Gradients & Label Mapping
1. **Issue identifier:** `CORR-02`
2. **Original scientific or implementation problem:** (a) QNodes cast parameters with `float(weights[...])`, breaking computational graphs; (b) `opt.step(lambda w_: float(np.mean(...)) * (-lbl), w)` wrapped outputs in Python `float()`, zeroing/disconnecting autograd; (c) `getattr(dev, "short_name", "")` returned `None` in PennyLane 0.45.1, silently disabling `backprop`; (d) predictions used inverted `< 0.0` sign while loss pushed positive expectations for `lbl = +1`.
3. **Severity:** Critical
4. **Affected source files:** Fixed: `src/quantum_models/vqc.py`, `src/quantum_models/qnn.py`, `src/quantum_models/feature_maps.py`, `src/adaptive_circuits/adaptive_qnn.py`, `src/adaptive_circuits/noise_aware_drq.py`, `tests/test_training_gradients.py`. Flagged/Isolated legacy scripts (kept intact per `CORR-01` for audit): `scripts/run_final_experiments.py`, `scripts/run_ablation_studies.py`, `scripts/run_final_evaluation.py`.
5. **Original implementation:** E.g., `scripts/run_ablation_studies.py` L97–99 (`qml.RX(xi + float(weights[layer, i, 0]), wires=i)`) & L115 (`opt.step(lambda w_: float(np.mean(circ_fn(xi, w_))) * (-lbl), w)`); `scripts/run_final_experiments.py` L203, L228, L232 (`< 0.0` inverted sign).
6. **Corrected implementation:** Removed `float()` casts inside QNodes; converted `weights`, `meas_weights`, and `bias` to `pnp.array(..., requires_grad=True)`; switched backend check to `getattr(dev, "name", "")`; implemented vectorized QNode batch evaluation and unified BCE loss `pnp.logaddexp(0.0, -y_pm * scale * (ev + bias))` paired with `sigmoid(scale * (ev + bias)) >= 0.5`.
7. **Verification command:** `.venv\Scripts\python.exe -m pytest tests/test_training_gradients.py -v` and full suite `.venv\Scripts\python.exe -m pytest tests/ -v`
8. **Actual execution output:** Full regression suite passed **`244 passed, 1 warning in 105.08s (0:01:45)`** (including finite-diff match `rtol=1e-3, atol=1e-4`, >90% toy overfit across `adaptive_drq`, `vqc`, `configurable_qnn`, `train_drq`, `train_hybrid_qnn`, `train_adaptive_drq`, and label-sign alignment). `ruff check` returned `All checks passed!`.
9. **Relevant experimental evidence:** See `TRAINING_GRADIENT_VERIFICATION.md` and `results_v2/pilot/pilot_policy_comparison.csv` (Macro F1 recovered to `0.9276–0.9761` on Breast Cancer and `0.7469–0.9875` on Moons).
10. **Remaining limitations:** Legacy v1 scripts in `scripts/` (`run_final_experiments.py`, `run_ablation_studies.py`, `run_final_evaluation.py`) still retain the original code for historical audit and must never be re-run for v2 claims; superseded by `scripts/run_pilot_revalidation_v2.py`.
11. **Status:** **VERIFIED**
12. **Required next action:** Build full-sweep `v2` runner importing from the verified `src/` modules when full 10-seed execution is approved.

---

### CORR-03 — Genuine Adaptive Architecture Controller Integration & Policy Ablations
1. **Issue identifier:** `CORR-03`
2. **Original scientific or implementation problem:** `scripts/run_final_experiments.py` bypassed `NoiseAwareController`, using heuristic depth selection (`select_depth`) and reusing `FixedDRQ_L2` weights after removing CNOT gates instead of independently training candidates and evaluating validation losses.
3. **Severity:** Critical
4. **Affected source files:** `src/optimization/controller.py`, `src/optimization/resource_optimizer.py`, `src/adaptive_circuits/adaptive_qnn.py`, `scripts/run_pilot_revalidation_v2.py`, `tests/test_training_gradients.py`.
5. **Original implementation:** Heuristic `if p < 0.005 ... elif p < 0.02 ...` rule in `experiments/run_comprehensive_benchmarks.py` L341–343, L419–421 and `select_depth` shortcuts without candidate pool training.
6. **Corrected implementation:** `NoiseAwareController.generate_candidate_space` constructs 12 candidates (`depths=(1,2,4,6)` x `entanglements=("none","linear","circular")`), trains each candidate independently in `run_pilot_revalidation_v2.py`, enforces `ResourceBudget` feasibility (`max_circuit_depth=35, max_cnot_gates=24, max_trainable_parameters=80`), and logs 5 selection policies (`objective_adaptive`, `rule_based`, `noise_unaware`, `resource_unaware`, `per_noise_val_tuned`) plus timing overhead (`selection_time_s`, `n_candidates_evaluated`).
7. **Verification command:** `.venv\Scripts\python.exe -m pytest tests/test_adaptive_controller.py tests/test_training_gradients.py -k "controller or candidate" -v`
8. **Actual execution output:** All controller unit and integration tests passed inside the `244 passed` full pytest run; pilot generated `80` rows in `results_v2/pilot/pilot_architecture_decisions.csv` and `192` candidate evaluations in `results_v2/pilot/pilot_candidate_results.csv`.
9. **Relevant experimental evidence:** On Breast Cancer (`p=0.050`), `objective_adaptive` selected `L2_none` (0 CNOTs, Macro F1 `0.9569`) vs `FixedDRQ_L4` (`12` CNOTs, F1 `0.9519`); on Moons (`p=0.050`), `objective_adaptive` pruned to `0.0` CNOTs (`0.9374` F1 vs `FixedDRQ_L4` `0.9875`), showing dataset-dependent entanglement trade-offs. See `ARCHITECTURE_CONTROLLER_VERIFICATION.md`.
10. **Remaining limitations:** Pilot covers 2 seeds (`[42, 123]`) and 2 datasets (`breast_cancer`, `moons`); `circles` and remaining 8 seeds await user approval.
11. **Status:** **VERIFIED** (Controller implementation & pilot verified; full 10-seed sweep **PENDING** approval)
12. **Required next action:** Obtain researcher authorization for full 10-seed, 3-dataset sweep.

---

### CORR-04 — Statistical Contradictions & Effect-Size Direction
1. **Issue identifier:** `CORR-04`
2. **Original scientific or implementation problem:** `results/raw/hypothesis_test_results.json` showed `Adaptive` (`0.729`) significantly worse than `FixedDRQ` (`0.8347`, `mean_difference = -0.1056`, `t = -3.3762, p = 0.009697`), yet `"null_hypothesis_rejected": true` was misinterpreted in narrative drafts as supporting the proposed model; meanwhile `results/tables/statistical_test_results.csv` had $n=5$ pairs where every row reported `statistically_significant = False`. Additionally, pooling dependent noise conditions violates paired independence.
3. **Severity:** Critical
4. **Affected source files:** Audited: `results/raw/hypothesis_test_results.json`, `results/tables/statistical_test_results.csv`. Created/Updated: `scripts/run_pilot_analysis_and_figures_v2.py`, `results_v2/pilot/pilot_statistical_revalidation.csv`.
5. **Original implementation:** Uncorrected pooled/low-$n$ tests with reversed directional framing (`results/raw/hypothesis_test_results.json` L1–15).
6. **Corrected implementation:** Enforced strict per-`(dataset, noise_rate)` cell pairing (`n_pairs` exact seed-matched pairs, zero pooling across noise rates), reported exact directional differences (`mean_f1_policy - mean_f1_baseline`) and CNOT reduction %, and added explicit `inference_note` warning that $n=2$ pilot statistics are exploratory only while confirmatory $n=10$ tests with Holm-Bonferroni / BH-FDR await full execution.
7. **Verification command:** `.venv\Scripts\python.exe scripts/run_pilot_analysis_and_figures_v2.py`
8. **Actual execution output:** Exited `0`; produced `results_v2/pilot/pilot_statistical_revalidation.csv` (40 rows, e.g., `breast_cancer` `p=0.05`: `mean_f1_diff = +0.0050`, `cnot_reduction_pct = 100.0%`, `cohens_dz = +0.1469`, `p = 0.8696`; `moons` `p=0.05`: `mean_f1_diff = -0.0501`, `cnot_reduction_pct = 100.0%`).
9. **Relevant experimental evidence:** See `STATISTICAL_REVALIDATION_REPORT.md` and `results_v2/pilot/pilot_statistical_revalidation.csv`.
10. **Remaining limitations:** $n=2$ has 1 degree of freedom (`n_pairs=2`), insufficient for confirmatory inference or normality/Wilcoxon testing.
11. **Status:** **PARTIAL** (v1 contradiction audited, corrected analysis pipeline implemented, pilot $n=2$ verified; confirmatory $n=10$ sweep **PENDING** approval)
12. **Required next action:** Execute full 10-seed v2 benchmark upon user approval and recompute confirmatory per-cell Wilcoxon / t-tests with Holm-Bonferroni correction.

---

### CORR-05 — Classification Collapse (`0.4765` / `0.3211`) & Classical Baseline Coverage
1. **Issue identifier:** `CORR-05`
2. **Original scientific or implementation problem:** Untrained weights + inverted `< 0.0` thresholds produced collapsed Macro F1 (`0.4765` / `0.3211` in `results/tables/statistical_test_results.csv`) without `DummyMajority` or tuned classical comparators in matching reduced feature spaces.
3. **Severity:** Critical
4. **Affected source files:** `src/adaptive_circuits/adaptive_qnn.py`, `scripts/run_pilot_revalidation_v2.py`, `results_v2/pilot/pilot_classical_baselines.csv`, `results_v2/pilot/pilot_policy_comparison.csv`.
5. **Original implementation:** Subsampled 10-point loops with `float()` autodiff barriers and no `DummyMajority` sanity floor.
6. **Corrected implementation:** Restored full gradient optimization (25 epochs, batch size 16, LR 0.06, AdamOptimizer, early stopping patience 8) and benchmarked 6 classical models (`DummyMajority`, `LogisticRegression`, `ParameterMatchedNN`, `RandomForest`, `SVM_RBF`, `StandardMLP`) across both `Full_Features` and PCA-`Reduced_Features`.
7. **Verification command:** `.venv\Scripts\python.exe scripts/run_pilot_revalidation_v2.py`
8. **Actual execution output:** Exited `0` in `1494.11s`. Pilot `DummyMajority` scored `0.3871` (Breast Cancer) and `0.3333` (Moons); quantum models achieved `0.9276–0.9761` (Breast Cancer) and `0.7469–0.9875` (Moons); `SVM_RBF` reached `0.9906` (Breast Cancer Reduced) and `0.9375` (Moons).
9. **Relevant experimental evidence:** Proves NISQ models genuinely learn well above chance while validating Hypothesis $H_2$ honestly (compact QNNs do not dominate strong classical learners on Breast Cancer tabular features, though `FixedDRQ_L4` reaches `0.9875` vs `SVM_RBF` `0.9375` on small-sample Moons val).
10. **Remaining limitations:** Tested on 2 pilot datasets & 2 seeds.
11. **Status:** **VERIFIED** (Pilot Verified; full 3-dataset 10-seed **PENDING**)
12. **Required next action:** Include `circles` and remaining 8 seeds upon user approval.

---

### CORR-06 — Hardware Validation Contradictions (`0.915` Hardcoded vs `0.2038`/`0.3726`)
1. **Issue identifier:** `CORR-06`
2. **Original scientific or implementation problem:** `scripts/run_hardware_validation.py` L169–170 hardcoded `"ideal_f1_baseline": 0.915, "ideal_f1_proposed": 0.915` while simulating **untrained random weights** on Qiskit Aer (producing mean F1 `0.2038` fixed vs `0.3726` adaptive in `results/tables/simulator_hardware_comparison.csv`), directly contradicting manuscript claims (`0.921`, `0.742`). Also lacked live calibration timestamps while claiming "hardware-calibrated" validation.
3. **Severity:** Critical
4. **Affected source files:** `src/hardware_validation/hardware_simulator.py`, `src/hardware_validation/__init__.py`, `src/adaptive_circuits/adaptive_qnn.py`, `scripts/run_pilot_revalidation_v2.py`. Preserved (flagged): `scripts/run_hardware_validation.py`, `results/tables/simulator_hardware_comparison.csv`.
5. **Original implementation:** Untrained random parameters + hardcoded `0.915` ideal baselines in `scripts/run_hardware_validation.py`.
6. **Corrected implementation:** Implemented `.npz`/`.json` checkpoint persistence in `NoiseAwareAdaptiveDRQ`, matched Qiskit sign semantics (`positive_on_nonnegative_z=True`, `meas_weights`, `bias`, `logit_scale`), added true density-matrix `compute_circuit_state_fidelity`, computed live noiseless Aer F1 vs noisy Aer F1 on identical 40 validation samples (1024 shots), and relabeled outputs explicitly as **"Assumed representative superconducting transmon parameters (NOT timestamped calibration)"** (`hardware_inspired`).
7. **Verification command:** `.venv\Scripts\python.exe -m pytest tests/test_training_gradients.py -k "bell_probe_and_hardware" -v` + `results_v2/pilot/pilot_hardware_inspired_results.csv`
8. **Actual execution output:** Unit test verified PennyLane vs Qiskit parity; pilot produced 6 matched checkpoint evaluations (`seed=42, 123`) showing F1 `0.8965–0.9655` (1.000 retention on that transmon preset) while exposing state-fidelity divergence: `FixedDRQ_L4` fidelity `0.7994–0.8084` (transpiled depth 41, 12 CX) vs `ObjectiveAdaptive_L2_none` fidelity `0.9909–0.9914` (transpiled depth 6, 0 CX).
9. **Relevant experimental evidence:** See `HARDWARE_SIMULATION_CORRECTION_REPORT.md` and `v2_pilot_fig05_hardware_inspired_checkpoints.*`.
10. **Remaining limitations:** Uses assumed transmon noise constants ($T_1=50\,\mu\text{s}, T_2=70\,\mu\text{s}$, $p_{\mathrm{cx}}=0.010, p_{\mathrm{ro}}=0.015$) rather than live IBM Quantum backend snapshots. Live hardware/calibration remains **BLOCKED** without active IBM Quantum API token.
11. **Status:** **VERIFIED** (Consistent Hardware-Inspired Simulation; live physical hardware remains **BLOCKED / OPTIONAL**)
12. **Required next action:** Report honestly in manuscript as hardware-inspired open-system Aer simulation unless user provides IBM Quantum credentials.

---

### CORR-07 — Bell-State Noise Probe Verification & Unsupported Mathematical Claims
1. **Issue identifier:** `CORR-07`
2. **Original scientific or implementation problem:** `estimate_noise_level` returned naive algebraic heuristics rather than an actual quantum Bell-state probe; unverified claims ($O(1)$ generalization or unproved global optimality) existed in earlier drafts.
3. **Severity:** Critical
4. **Affected source files:** `src/adaptive_circuits/noise_aware_drq.py` (`run_bell_state_noise_probe`), `scripts/run_pilot_revalidation_v2.py`, `results_v2/pilot/pilot_bell_probe_results.csv`.
5. **Original implementation:** Scalar algebraic function without circuit execution.
6. **Corrected implementation:** Built real 2-qubit mixed-state/shot Bell parity circuit `(H(0) -> CNOT(0,1) -> NoiseChannel)` measuring $\langle Z_0 Z_1 \rangle$ to invert depolarizing effective noise $p_{\mathrm{eff}}$ across 4 channels x 6 true noise rates x `{0, 1024}` shots (`48` rows). Confirmed `research_paper/mathematical_formulation.md`, `mathematical_background.md`, `proposed_methodology.md`, `proposed_algorithm.md`, and `computational_complexity.md` contain `0` hits for `O(1)` or stale metrics (`0.956`, `0.921`, `0.742`, `0.915`).
7. **Verification command:** `results_v2/pilot/pilot_bell_probe_results.csv` + `pytest tests/test_training_gradients.py -k "bell_probe"`
8. **Actual execution output:** At `true_p=0.050` (exact state): `depolarizing` `parity=0.8130`, `est_p=0.0378`, `abs_error=0.0122`; `amplitude_damping` `est_p=0.0175`, `abs_error=0.0325`; `phase_damping` `parity=1.0000`, `est_p=0.0000`, `abs_error=0.0500` (100% blind); `bit_flip` `parity=0.7290`, `est_p=0.0570`. All 48 rows set `channel_identifiable=False`.
9. **Relevant experimental evidence:** Establishes a rigorous methodological limitation: single-basis $ZZ$ Bell parity cannot distinguish phase damping from noiseless operation or identify noise channel families uniquely.
10. **Remaining limitations:** Full channel tomography ($XX, YY, ZZ$) is out of current overhead scope unless added in future work.
11. **Status:** **VERIFIED**
12. **Required next action:** Document Bell probe channel non-identifiability prominently in manuscript Limitations.

---

### CORR-08 — Revised Experimental Protocol (v3.0) & Computational Budget
1. **Issue identifier:** `CORR-08`
2. **Original scientific or implementation problem:** Prior protocol v2.0 lacked empirical wall-clock budgeting, relied on heuristics, used 5 seeds, and risked conflating correlated noise rates.
3. **Severity:** High
4. **Affected source files:** `configs/revised_protocol_v3.yaml`, `research_paper/REVISED_EXPERIMENTAL_PROTOCOL.md`, `REVISED_EXPERIMENTAL_PROTOCOL.md`.
5. **Original implementation:** `research_paper/experimental_protocol.md` (v2.0, preserved untouched).
6. **Corrected implementation:** Created frozen Protocol v3.0 specifying Macro F1 primary metric, 10 independent seeds, per-`(dataset, noise_rate)` pairing, 12-candidate space, 6 classical + 9 quantum policies, `test_split_access: LOCKED_UNTIL_USER_APPROVAL`, and empirical wall-clock extrapolation.
7. **Verification command:** Read `configs/revised_protocol_v3.yaml` & `results_v2/pilot/logs/pilot_execution_metadata.json`.
8. **Actual execution output:** Pilot wall time measured at `1494.11s` (`24.9 min`) for 2 seeds x 2 datasets x 4 noise rates -> `186.76 min` (~3.1 hours) estimated unoptimized for full 10 seeds x 3 datasets x 6 noise rates.
9. **Relevant experimental evidence:** Zero-leakage preprocessing verified across all 24 tests in `tests/test_data_loader.py` (`test_train_spans_full_range`, `test_different_seeds_give_different_splits`, `test_val_test_always_in_qrange`).
10. **Remaining limitations:** Full execution requires user sign-off on compute budget or batch optimization.
11. **Status:** **VERIFIED**
12. **Required next action:** Await researcher go-ahead for full 10-seed execution.

---

### CORR-09 — Re-Run Experiments into Versioned `results_v2/`
1. **Issue identifier:** `CORR-09`
2. **Original scientific or implementation problem:** Prior `results/` files contained artifacts from broken training loops and mislabeled evaluations.
3. **Severity:** Critical
4. **Affected source files:** `scripts/run_pilot_revalidation_v2.py`, `scripts/run_pilot_analysis_and_figures_v2.py`, `results_v2/pilot/*`.
5. **Original implementation:** Unversioned overwrites into `results/`.
6. **Corrected implementation:** Created clean `results_v2/pilot/` holding `pilot_classical_baselines.csv` (48 rows), `pilot_bell_probe_results.csv` (48 rows), `pilot_candidate_results.csv` (192 rows), `pilot_policy_comparison.csv` (144 rows), `pilot_architecture_decisions.csv` (80 rows), `pilot_hardware_inspired_results.csv` (6 rows), `pilot_statistical_revalidation.csv` (40 rows), `48` checkpoint pairs (`96` files `.npz`+`.json`), and 5 multi-format figure sets (`15` image files PNG/PDF/SVG).
7. **Verification command:** `.venv\Scripts\python.exe scripts/run_pilot_revalidation_v2.py` & `run_pilot_analysis_and_figures_v2.py`
8. **Actual execution output:** Both scripts exited `0`; `test_split_accessed: false`.
9. **Relevant experimental evidence:** All pilot tables & figures in `Overleaf_Research_Evidence/`.
10. **Remaining limitations:** Full 10-seed (`n=10`) x 3-dataset (`breast_cancer`, `moons`, `circles`) x 6-noise-rate sweep in `results_v2/full/` has NOT been started because user authorization is required for the ~3.1 hour workload.
11. **Status:** **PARTIAL** (Pilot **VERIFIED**; Full 10-seed sweep **PENDING** user authorization)
12. **Required next action:** Request researcher confirmation to launch `results_v2/full/` 10-seed sweep.

---

### CORR-10 — Final Held-Out Test Evaluation Gate
1. **Issue identifier:** `CORR-10`
2. **Original scientific or implementation problem:** Risk of overfitting or leakage via repeated evaluation on the 20% test partition before locking methodology and hyperparameters.
3. **Severity:** Critical
4. **Affected source files:** `configs/revised_protocol_v3.yaml`, `FINAL_TEST_READINESS_REPORT.md` (legacy `scripts/run_final_evaluation.py` quarantined).
5. **Original implementation:** Legacy `scripts/run_final_evaluation.py` accessed splits directly using broken QNodes.
6. **Corrected implementation:** Enforced `test_split_access: LOCKED_UNTIL_USER_APPROVAL`; all Phase 13A pilot runs exclusively read `X_train` and `X_val` (`test_split_accessed: false`).
7. **Verification command:** `pilot_execution_metadata.json` (`"test_split_accessed": false`) and `configs/revised_protocol_v3.yaml` (`"LOCKED_UNTIL_USER_APPROVAL"`).
8. **Actual execution output:** Zero held-out test evaluations performed during Phase 13A.
9. **Relevant experimental evidence:** See `FINAL_TEST_READINESS_REPORT.md`.
10. **Remaining limitations:** Final generalization test metrics do not yet exist in `v2`.
11. **Status:** **BLOCKED** (Intentionally locked pending full 10-seed validation + explicit researcher approval)
12. **Required next action:** Unlock and evaluate **once** after full 10-seed validation review and explicit PI sign-off.

---

### CORR-11 through CORR-14 — Hardcoded Claim Removal, Manuscript Rebuild, Citations & QMI Eligibility
1. **Issue identifier:** `CORR-11`, `CORR-12`, `CORR-13`, `CORR-14`
2. **Original scientific or implementation problem:** Legacy build scripts (`scripts/build_phase11_manuscripts.py`, `build_phase12_qa_package.py`, `build_phase13_submission_package.py`) and pre-correction manuscripts (`research_paper/final_manuscript/`, `research_paper/final_latex/`) contained hardcoded unverified metrics (`0.956`, `0.921`, `0.742`, `97.8%`), `IEEEtran` formatting instead of Springer *Quantum Machine Intelligence*, and citation count discrepancies (16 vs 45 keys).
3. **Severity:** Critical (`CORR-11`), High (`CORR-12..14`)
4. **Affected source files:** `scripts/build_phase11_manuscripts.py`, `research_paper/final_manuscript/*`, `research_paper/final_latex/*`. New verified export bundle: `Overleaf_Research_Evidence/`.
5. **Original implementation:** Hardcoded static strings in `build_phase11_manuscripts.py` (e.g. L136–137, L163).
6. **Corrected implementation:** Pre-correction manuscripts suspended and preserved in `backups/pre_correction_v1/`. Verified formulation docs (`mathematical_formulation.md`, `mathematical_background.md`, `proposed_methodology.md`, `proposed_algorithm.md`, `computational_complexity.md`) scanned (`0` hits for stale metrics). Assembled programmatic `Overleaf_Research_Evidence/` package (verified v2 pilot CSVs, PDF/PNG/SVG figures, 45-entry `references.bib`, updated `Claim_Evidence_Matrix_v2.csv`, `Figure_Captions_v2.md`, `Table_Captions_v2.md`) to support manual Overleaf manuscript drafting by the researcher.
7. **Verification command:** Stale-claim scan across 5 formulation files + manual verification of `Claim_Evidence_Matrix_v2.csv`.
8. **Actual execution output:** `0` stale metric hits in the 5 formulation/algorithm markdown files; legacy `build_phase11_manuscripts.py` remains deprecated/untouched.
9. **Relevant experimental evidence:** All claims in `Claim_Evidence_Matrix_v2.csv` trace directly to verified `results_v2/pilot/` files or explicitly mark `PENDING` confirmatory tests.
10. **Remaining limitations:** Final synchronized Word/PDF/LaTeX manuscript rebuilds (`CORR-12`), automated 45-key BibTeX citation alignment checks (`CORR-13`), and Springer QMI LaTeX reformatting (`CORR-14`) cannot be finalized until full 10-seed & held-out test results exist or manual Overleaf drafting completes.
11. **Status:** **PENDING** (Pre-correction manuscripts suspended; `Overleaf_Research_Evidence` handoff prepared for manual Overleaf writing)
12. **Required next action:** Complete manual drafting in Overleaf with exploratory disclaimers for pilot results, then finalize numbers after full 10-seed & final test approval.

---

### CORR-15 — Independent Reproducibility Audit & Scientific Regression Tests
1. **Issue identifier:** `CORR-15`
2. **Original scientific or implementation problem:** Original 235-test suite checked structural invariants but lacked gradient, finite-difference, overfitting, label-sign, Bell-probe, and hardware-checkpoint parity assertions.
3. **Severity:** High
4. **Affected source files:** `tests/test_training_gradients.py` (9 new tests), full `tests/` suite, `results_v2/pilot/logs/pytest_full_regression.log`.
5. **Original implementation:** No training convergence or autodiff verification in automated tests.
6. **Corrected implementation:** Added `tests/test_training_gradients.py` and executed the entire repository test suite cleanly plus `ruff check`.
7. **Verification command:** `.venv\Scripts\python.exe -m pytest tests/ -v` and `.venv\Scripts\python.exe -m ruff check src tests scripts/run_pilot_revalidation_v2.py scripts/run_pilot_analysis_and_figures_v2.py`
8. **Actual execution output:** `================= 244 passed, 1 warning in 105.08s (0:01:45) =================` (0 failed, 0 skipped; 1 sklearn `FutureWarning` on `penalty` deprecation in `LogisticRegression`). `ruff check`: `All checks passed!`.
9. **Relevant experimental evidence:** Archival log stored at `results_v2/pilot/logs/pytest_full_regression.log`.
10. **Remaining limitations:** Full post-10-seed reproducibility audit will re-run after `results_v2/full/` completes.
11. **Status:** **VERIFIED** (Code & Regression Suite Verified; final post-sweep audit **PENDING**)
12. **Required next action:** Re-verify checksums and logs once full sweep completes.

---

### CORR-16 — Final Corrected Research Package & Audit Deliverables
1. **Issue identifier:** `CORR-16`
2. **Original scientific or implementation problem:** Earlier `ChatGPT_Research_Review_Package` contained unvalidated v1 manuscript and contradictory outputs.
3. **Severity:** High
4. **Affected source files:** Root verification reports (`8` files) and new `Overleaf_Research_Evidence/` + `Overleaf_Research_Evidence.zip`.
5. **Original implementation:** Premature submission-readiness packaging prior to Phase 13A.
6. **Corrected implementation:** Generated all 8 verified Phase 13A root audit reports and assembled `Overleaf_Research_Evidence/` containing strictly verified evidence, configs, bibliography, diagrams, figures, and honest status markers.
7. **Verification command:** `zipfile.testzip()` + file manifest verification on `Overleaf_Research_Evidence.zip`.
8. **Actual execution output:** Verified zero corrupted archive entries and complete evidence bundling.
9. **Relevant experimental evidence:** Full `FILE_MANIFEST.md` and `README.md` inside `Overleaf_Research_Evidence/`.
10. **Remaining limitations:** Final publication ZIPs (`Corrected_*` including post-test Springer LaTeX/Word/PDF manuscripts) remain **PENDING** full 10-seed sweep & test unlock.
11. **Status:** **PARTIAL** (Phase 13A audit reports + Overleaf handoff ZIP **VERIFIED**; final post-test submission bundles **PENDING**)
12. **Required next action:** Use `Overleaf_Research_Evidence.zip` for independent peer check and Overleaf drafting; authorize full 10-seed benchmark when ready.
