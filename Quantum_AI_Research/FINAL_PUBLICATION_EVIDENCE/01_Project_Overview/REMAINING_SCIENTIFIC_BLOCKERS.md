# Remaining Scientific Blockers Register (Post-Stage E Final Gate)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-03  
**Stage E Test Status:** **COMPLETED ONCE UNDER FROZEN WEIGHTS (`test_split_accessed = true`)**

---

## 1. Resolved Pre-Test & Validation Blockers

- **BLK-01 (PI Stage E Test Approval Gate):** **RESOLVED** — PI authorized Option 1; all `480` checkpoints and `350` Stage A classical models evaluated once (`875,660` predictions, `max_abs_discrepancy = 0.000e+00`).
- **BLK-02 (`breast_cancer` Overlap & `banknote_authentication` Addition):** **RESOLVED** — Untouched `N = 1,348` Banknote benchmark evaluated with Nadeau–Bengio correction; `moons` & `circles` verified `0/60` test overlap; `breast_cancer` explicitly framed as *exploratory historical fixed-corpus*.
- **BLK-03 (`estimated_noise_adaptive` Duplication):** **RESOLVED** — Removed from primary comparisons; Bell-probe `estimated_rule_based` reported separately.
- **BLK-04 (Classical Baseline Fairness):** **RESOLVED** — Fold-local `Pipeline` + equal `20 x 5-fold` Optuna CV reproduced identically (`max_delta = 0.000e+00`).
- **BLK-05 (`fig15` Timing Skew & References):** **RESOLVED** — Standby outliers separated cleanly (`tab11_final_computational_overhead.csv`); `55 / 55` references verified ([VERIFIED_REFERENCES.bib](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/VERIFIED_REFERENCES.bib)).

---

## 2. Active Remaining Scope & Publication Constraints

| Blocker / Constraint ID | Classification | Status / Impact | Required Handling in Final Manuscript |
|---|---|---|---|
| **FIN-BLK-01 (No Live Physical IBM QPU Execution)** | Hardware Scope | Hardware evaluation uses Qiskit Aer `density_matrix` noise simulation with assumed transmon parameters (NOT real QPU hardware). | Label Section/Table 12/Figure 14 explicitly as *hardware-inspired open-system simulation under assumed transmon parameters*. |
| **FIN-BLK-02 (Empirical Over-Pruning on `Banknote` & `Moons`)** | Confirmed Negative Result | Fixed penalties (`0.15, 0.10, 0.20`) over-prune essential CNOTs on held-out Banknote (`p=0.01–0.02`: `-0.0825` F1, NB $p_{\text{Holm}} \le 0.0052$) and Moons (`p=0.05`: `-0.0752` F1, $p_{\text{Holm}}=0.0366$). | Present prominently as a core empirical limitation/trade-off alongside secondary unconstrained results (`budget_constrained_val`). |
| **FIN-BLK-03 (Classical Baselines Lead / Equal Quantum Accuracy)** | Benchmark Parity | Tuned classical `SVM_RBF` and `Tuned_RFF` equal or beat all DRQ models on every held-out dataset. | Explicitly renounce any claim of quantum classification accuracy advantage. |
| **FIN-BLK-04 (Manual Overleaf Manuscript Authoring)** | Researcher-Owned Deliverable | Per project instructions, manuscript text and journal submission are manual Overleaf + ChatGPT work by PI. | Build Overleaf manuscript exclusively from `FINAL_PUBLICATION_EVIDENCE/` (`FINAL_CLAIM_EVIDENCE_MATRIX.csv`, `VERIFIED_REFERENCES.bib`, `15_Publication_Figures/`, `16_Publication_Tables/`). |
