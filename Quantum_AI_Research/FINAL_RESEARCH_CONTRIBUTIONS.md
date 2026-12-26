# Final Verified Research Contributions & Novelty Statement (`FINAL_RESEARCH_CONTRIBUTIONS.md`)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Verification Basis:** [FINAL_HELD_OUT_TEST_RESULTS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_HELD_OUT_TEST_RESULTS.csv), [FINAL_CLAIM_EVIDENCE_MATRIX.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_CLAIM_EVIDENCE_MATRIX.csv), and [VERIFIED_REFERENCES.bib](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/VERIFIED_REFERENCES.bib)

---

## 1. Verified Contributions Confirmed Through Held-Out Stage E Evaluation

1. **Controlled Post-Training Resource-Aware Architecture Selection Framework (`NA-ADR-HQNN`):**
   Decouples clean statevector training over `480` frozen checkpoints ($L \in \{1,2,4,6\} \times \{\text{none}, \text{linear}, \text{circular}\}$ across `4` datasets $\times$ `10` seeds) from canonical ASAP DAG-constrained noisy validation selection (`objective_adaptive`, fixed $(\lambda_g, \lambda_d, \lambda_r)=(0.15, 0.10, 0.20)$), isolating architecture-selection effects cleanly without retraining or post-test tuning.
2. **Held-Out Characterization of Entanglement Necessity vs. Over-Pruning Trade-Offs (Positive & Negative Findings):**
   - **Positive CNOT Elimination Regime:** On **Concentric Circles** (`p=0.050`: `0.9750` vs `0.9700` `FixedDRQ_L4`, `+0.0050`, `100%` CNOT reduction) and **exploratory Breast Cancer** (`p=0.050`: `0.9139` vs `0.9083`, `+0.0055`, `100%` CNOT reduction), `objective_adaptive` eliminates all two-qubit gates cleanly while raising Aer transmon state fidelity (`0.8033 -> 0.9910`) and accelerating held-out deployment inference (`2.12s -> 0.34s`).
   - **Verified Negative / Over-Pruning Regime:** On entanglement-critical **Banknote Authentication** (`p=0.010/0.020`: `0.9074/0.9067` vs `0.9899/0.9892`, `-0.0825` Macro F1, Nadeau–Bengio $p_{\text{Holm}} \le 0.0052$) and **Two Moons** (`p=0.050`: `0.9023` vs `0.9775`, `-0.0752`, $p_{\text{Holm}} = 0.0366$), fixed resource penalty weights prematurely collapse CNOT entanglement, demonstrating that resource penalties must adapt to dataset entanglement sensitivity.
   - **Advantage Over Fixed Heuristic Contraction at Severe Noise:** Across all `4` held-out test benchmarks at `p=0.050`, `objective_adaptive` outperforms depth-1 `rule_based` (`+0.0725` Banknote NB $p_{\text{Holm}}=0.00042$; `+0.1161` Moons $p_{\text{Holm}}=0.0139$; `+0.0512` BC Wilcoxon $p_{\text{Holm}}=0.0117$).
3. **Formal & Empirical Proof of Single-Basis $ZZ$ Bell-State Parity Non-Identifiability:**
   Demonstrated mathematically and across `72` probe experiments plus `2,160` Stage E held-out multi-channel tests that single-basis $\langle Z_0 Z_1 \rangle$ parity probing is `100%` blind to pure `phase_damping` (`p_est = 0.0000`), causing `estimated_rule_based` to mis-select architectures under dephasing.
4. **Canonical ASAP DAG Verification & Fold-Local Classical Parity Benchmarking:**
   Reconciled logical circuit depth discrepancies (`4q L6_circular = 42 > 35`), quantified full `875,660`-prediction Stage E reproducibility (`max_abs_discrepancy = 0.000e+00`), separated standby-dilated vs clean active-CPU offline search overhead (`tab11`), and benchmarked honestly against fold-local `Pipeline`-tuned `SVM_RBF` (`0.9981` Banknote, `0.9746` BC Full, `0.9850` Circles) and `51`-parameter `Tuned_RFF` (`0.9978` Banknote, `0.9825` Moons).

---

## 2. Explicit Scope Exclusions

This study explicitly **does NOT claim**: (i) quantum computational or accuracy advantage over tuned classical kernel/RFF models, (ii) non-inferiority of `objective_adaptive` on entanglement-critical tasks (`Banknote`, `Moons`), (iii) untouched out-of-sample independence on `breast_cancer` (`DATASET_SPLIT_OVERLAP_MATRIX.csv`), (iv) independent adaptivity for `estimated_noise_adaptive`, or (v) physical IBM Quantum QPU hardware validation.
