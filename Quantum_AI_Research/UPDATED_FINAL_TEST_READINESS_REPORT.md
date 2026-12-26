# Updated Final Held-Out Test Readiness Report (Phase 13E — Priority 10 Approval Gate)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Audit Date:** 2026-12-02  
**Held-Out Test Partition Policy:** **LOCKED (`test_split_access: LOCKED_UNTIL_USER_APPROVAL`)**  
**Supersedes:** [FINAL_TEST_READINESS_REPORT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_TEST_READINESS_REPORT.md)

---

## 1. Executive Decision Summary: Hold Before Unlocking `X_test, y_test`

Phase 13E uncovered **two substantive protocol/narrative issues** that must be formally decided by the Principal Investigator **before** unlocking `X_test, y_test` (or before locking the final test-run script), plus **three documentation/metadata defects** already resolved in this audit:

| Issue Identified in Phase 13E | Impact Before Final Held-Out Test | Resolution Status | Action Required from PI |
|---|---|---|---|
| **1. `breast_cancer` ($N=569$) Corpus Overlap** (`DATASET_SPLIT_OVERLAP_MATRIX.csv`) | `seed=42` has **`50 / 114` (`43.86%`)** Phase 4 exposed test observations in `v3_1_test` (`64/114` in `val`, `0` in `train`), while the remaining `9` seeds (`123..512`) distribute all `114` exposed rows across `train` (`64–79`), `val` (`19–28`), and `test` (`13–25`, `11.40%–21.93%`). Claiming `seed != 42` is "untouched/independent" is invalid. | Audited & quantified (`HISTORICAL_TEST_EXPOSURE_AUDIT.md`) | **Decision A:** Either add a genuinely untouched public tabular benchmark (e.g., Ionosphere / Banknote / Sonar / Pima / Heart Disease) prior to unlocking test, OR accept `breast_cancer` strictly as an exploratory fixed-corpus benchmark with mandatory historical-exposure disclosure. |
| **2. `estimated_noise_adaptive == objective_adaptive` Duplication** (`450/450 = 100%` identical) | `p_eff` does not enter `objective_adaptive` inside `controller.py`. Reporting both as distinct adaptive policies inflates policy tables artificially. | Audited (`NOISE_ESTIMATION_POLICY_AUDIT.md`) | **Decision B:** Approve collapsing `estimated_noise_adaptive` out of proposed-policy tables (retaining Bell-probe audit cleanly against `rule_based` / `estimated_rule_based`). |
| **3. Classical `SVM_RBF` Untuned & `Tuned_RFF` Outer-Split Scaling** | Untuned `SVC` lost `-0.0200` on `moons` (`0.9624` vs `0.9824` tuned `Pipeline_Tuned_SVM_RBF`); outer scaling vs fold-local Pipeline differed by `<=0.005` on RFF. | Quantified on `val` split (`CLASSICAL_BASELINE_FAIRNESS_REPORT.md`) | **Decision C:** Approve either disclosing frozen `v3_1` classical configs cleanly or upgrading classical test evaluation to fold-local `Pipeline` + Optuna-tuned `SVM_RBF` & `Tuned_RFF`. |
| **4. `references.bib` Corrupted DOIs/Authors** | 12+ entries in legacy `references.bib` had wrong DOIs, corrupted authors (`Wang2022`, `Pesah2021`, `Skolik2022`, `Liu2021`, `Jerbi2023`, `Kuo2021`), or unverified IDs (`Sannia2023`, `Alam2020`, `He2023`, `Shaydulin2021`, `Nannicini2022`). | **FIXED** in [VERIFIED_REFERENCES.bib](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/VERIFIED_REFERENCES.bib) & [REFERENCE_METADATA_AUDIT.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/REFERENCE_METADATA_AUDIT.csv) | None — use `VERIFIED_REFERENCES.bib` exclusively. |
| **5. Prediction, Statistical & Overhead Audits** | Recomputed `139,680` predictions (`max_abs_discrepancy = 0.000e+00`), `144` stat comparisons (`max_delta <= 1.73e-17`), and isolated `3` sleep-dilated `BC` shards (`~4700s` vs active `median 777.68s`). | **VERIFIED** (`VALIDATION_PREDICTIONS.csv`, `METRIC_VERIFICATION_REPORT.md`, `INDEPENDENT_STATISTICAL_VERIFICATION.md`, `COMPUTATIONAL_OVERHEAD_VERIFICATION.md`) | Flag sleep-dilated `fig15` mean when drafting Overleaf manuscript. |

---

## 2. Frozen Artifact Integrity Status

- **Protocol Freeze:** [FROZEN_EXPERIMENTAL_PROTOCOL.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FROZEN_EXPERIMENTAL_PROTOCOL.md) and [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json) remain untouched (`360/360` checkpoints, `test_split_accessed: false`).
- **Software Quality Check:** Existing `src/` codebase was **NOT modified** during Phase 13E audits (only read-only verification scripts were run and audit reports/CSVs written), keeping prior `270/270` `pytest` (`results_v2/phase13b_pytest_full.log`) and `ruff` checks valid. We will re-run `pytest` + `ruff` immediately after finalizing all Phase 13E artifacts to confirm zero regression.

---

## 3. Approval Checkpoint Request to Researcher

**Execution is STOPPED cleanly with `X_test, y_test` still 100% LOCKED.**

Please reply with your explicit authorization specifying:
1. **Whether to unlock and run final held-out evaluation** on the currently frozen `v3_1` benchmarks as-is (with full `breast_cancer` corpus disclosure + collapsing duplicate `estimated_noise_adaptive` + noting classical `SVM_RBF` config), **OR**
2. **Whether you prefer to apply Protocol v3.2 adjustments first** (e.g., adding a fresh zero-exposure real tabular dataset and/or upgrading classical baselines to fold-local `Pipeline`-tuned `SVM_RBF` / `Tuned_RFF` prior to final held-out test unlocking).
