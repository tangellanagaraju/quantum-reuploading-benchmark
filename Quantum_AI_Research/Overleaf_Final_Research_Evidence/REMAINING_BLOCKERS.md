# Remaining Scientific & Execution Blockers (Phase 13C)

**Date:** 2026-12-02  
**Status:** Stopped cleanly at the Researcher Final Approval Checkpoint.

---

## 1. Active Blockers Requiring External Decision / Credentials

| Blocker ID | Blocker Description | Impact on Manuscript & Deliverables | Path to Resolution |
|---|---|---|---|
| **BLK-01** | **Sealed 20% Held-Out Test Evaluation (`LOCKED_UNTIL_USER_APPROVAL`)** | Current verified empirical figures & tables (`results_v3_1/`) strictly report **Validation Split** performance (`n=10` seeds). Final out-of-sample generalization numbers on `X_test, y_test` do not exist yet. | Authorize **one-time final evaluation** of frozen `results_v3_1/` models/policies onto `results_v3_1/test/`. |
| **BLK-02** | **Physical IBM Quantum Hardware Execution (`BLOCKED / OPTIONAL`)** | Live physical QPU runs and timestamped backend calibration snapshots were not possible without an active IBM Quantum API token. Current Aer simulations (`tab12_hardware_inspired_simulation.csv`) strictly reflect **assumed representative transmon parameters** (`hardware-inspired open-system simulation`). | Provide IBM Quantum Runtime credentials if physical QPU verification is desired, or report clearly as simulated transmon-inspired evaluation. |
| **BLK-03** | **Manual Overleaf Manuscript Authoring (User-Owned)** | Legacy pre-correction manuscripts in `research_paper/final_manuscript/` and `final_latex/` remain **SUSPENDED** (`backups/pre_correction_v1/` preserved for audit). New figures, LaTeX tables, equations, and claim-evidence matrix are prepared in `Overleaf_Final_Research_Evidence/` for your manual writing with ChatGPT. | Draft updated Springer *Quantum Machine Intelligence* manuscript in Overleaf strictly following `CLAIM_EVIDENCE_MATRIX.csv`, updating test numbers once `BLK-01` resolves. |

---

## 2. Methodological Limitations Documented (Non-Blocking for Honest Publication)

1. **Repeated-Holdout Correlation on Fixed Breast Cancer Corpus ($N=569$):** 10 random seeds share overlapping samples; cross-split $p$-values are sensitivity indicators rather than i.i.d. tests.
2. **Over-Pruning Trade-off on Moons (`p=0.050`):** Fixed penalties $(\lambda_g=0.15, \lambda_d=0.10, \lambda_r=0.20)$ significantly degrade Two Moons Macro F1 by `-0.0653` at `p=0.050`, demonstrating sensitivity to fixed penalty calibration on non-linear interlocking boundaries.
3. **Offline Search Cost vs. Inference Speedup:** Full 12-candidate training + validation sweep costs `~8.5x` more compute than training `FixedDRQ_L4` alone on Breast Cancer (`908s` vs `107s` median), even though selected-circuit deployment inference is `~5.7x` faster (`0.425s` vs `2.429s`).
4. **Classical Competitiveness (`H_2`):** `SVM_RBF` and train-CV `Tuned_RFF` match or outperform compact QNNs across clean validation splits.
