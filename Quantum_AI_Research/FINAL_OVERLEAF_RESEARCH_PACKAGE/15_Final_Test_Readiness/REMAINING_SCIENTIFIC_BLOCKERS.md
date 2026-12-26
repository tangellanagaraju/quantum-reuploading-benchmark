# Remaining Scientific Blockers Register (Phase 13E — Post-Audit)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-02  
**Test Access State:** **LOCKED (`test_split_access = LOCKED_UNTIL_USER_APPROVAL`)**

---

## 1. Critical Blockers to Held-Out Test Unlocking & Final Submission

| Blocker ID | Classification | Exact Finding | Required Resolution Before Publication |
|---|---|---|---|
| **BLK-01 (PI Approval Gate)** | Process / Governance | `X_test, y_test` remain strictly locked per protocol freeze. Zero held-out test results exist yet. | Principal Investigator approval via [UPDATED_FINAL_TEST_READINESS_REPORT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/UPDATED_FINAL_TEST_READINESS_REPORT.md). |
| **BLK-02 (`breast_cancer` Corpus Overlap)** | Data Independence | Every one of the 10 `v3_1` `breast_cancer` seeds (`42..512`) distributes all `114` historical Phase 4 test observations across `train` (`64–79`), `val` (`19–28`), and `test` (`13–25`, `11.40%–21.93%`). Only `moons` (`0` overlap) and `circles` (`0` on 9/10 seeds) are clean. | Either add a fresh zero-exposure tabular benchmark prior to unlocking final test evaluation OR disclose `breast_cancer` as an exploratory fixed-corpus dataset with historical exposure rather than an untouched test benchmark. |
| **BLK-03 (`estimated_noise_adaptive` Duplication)** | Experimental Design / Reporting | `objective_adaptive` ignores `p_eff` (`controller.py` L273–296), yielding `450/450` (`100%`) identical selections with `estimated_noise_adaptive` across depolarizing and extra channels. | Collapse `estimated_noise_adaptive` out of final test comparative claims and evaluate `objective_adaptive` cleanly alongside `rule_based` vs `estimated_rule_based` (where `p_est` actively enters decisions). |
| **BLK-04 (Classical Baseline Asymmetry)** | Comparator Fairness | Frozen `v3_1` `SVM_RBF` is untuned default `SVC(C=1.0, gamma="scale")` (losing `-0.0200` on `moons` vs tuned `Pipeline_Tuned_SVM_RBF`), `RandomForest` is fixed depth-5, and `Tuned_RFF` fitted outer `StandardScaler`/`PCA`/`MinMaxScaler` before 5-fold inner CV (`<=0.005` effect). | Disclose exact frozen hyperparameters or approve fold-local `Pipeline`-tuned `SVM_RBF` & `Tuned_RFF` upgrade before final held-out test run. |
| **BLK-05 (`fig15` Timing Skew & Unverified Legacy Drafts)** | Figures & Citations | `fig15` plots BC arithmetic mean (`2,235.25s`) inflated `3.12x` by `3` sleep-dilated Phase 13B `L6_linear` timestamps (`~4,700s` each; fresh `n=7` median `777.68s`, `tab11` median `908.19s`). Legacy `research_paper/final_latex/references.bib` contained 12+ corrupted/misattributed DOIs/authors (fixed in `VERIFIED_REFERENCES.bib`). | Author manual Overleaf manuscript strictly from `VERIFIED_REFERENCES.bib`, `FINAL_CLAIM_EVIDENCE_MATRIX.csv`, and `tab11` medians (noting sleep-dilated outlier shards). |
| **BLK-06 (No Live Physical QPU Execution)** | Hardware Scope | No live IBM Quantum Runtime backend job executed (`hardware_inspired` uses Qiskit Aer `density_matrix` with assumed transmon parameters). | Explicitly classify Section on hardware evaluation as *hardware-inspired open-system density-matrix simulation* — never physical QPU validation. |
