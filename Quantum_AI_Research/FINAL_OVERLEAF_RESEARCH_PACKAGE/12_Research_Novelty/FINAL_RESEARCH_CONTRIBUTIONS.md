# Final Verified Research Contributions & Novelty Statement

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Verification Basis:** [FINAL_CLAIM_EVIDENCE_MATRIX.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_CLAIM_EVIDENCE_MATRIX.csv), [LITERATURE_NOVELTY_MATRIX.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/LITERATURE_NOVELTY_MATRIX.csv), and [VERIFIED_REFERENCES.bib](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/VERIFIED_REFERENCES.bib)

---

## 1. Strictly Grounded Scientific Contributions

1. **Controlled Isolation of Post-Training Resource-Aware Architecture Selection in Data Re-Uploading QNNs (`NA-ADR-HQNN`):**
   Unlike weight-sharing SuperCircuit frameworks (`Wang2022QuantumNAS`) or continuous differentiable QAS (`Zhang2022DQAS`), we decouple clean statevector training over a structured `12`-candidate grid ($L \in \{1, 2, 4, 6\} \times \{\text{none}, \text{linear}, \text{circular}\}$) from canonical ASAP DAG-constrained multi-objective validation selection (`objective_adaptive`). This isolates **pure architecture-selection effects** from optimization dynamics.
2. **Empirical Demonstration of Task-Dependent Entanglement Pruning Trade-Offs (Positive & Negative Evidence):**
   - Under `p=0.050` depolarizing noise on linearly separable/radial tasks (`breast_cancer`, `circles`), `objective_adaptive` eliminates `100%` of two-qubit CNOT gates while achieving `0.9126` vs `0.9208` (`FixedDRQ_L4`) on Breast Cancer (beating heuristic `rule_based` `0.8810`, `p_Holm=0.0117`) and `0.9850` vs `0.9875` on Circles, boosting Qiskit Aer transmon-inspired state fidelity from `0.8048` (`FixedDRQ_L4`) to `0.9911`. Consistent with ICML 2025 limits on deep data re-uploading (`Wang2025ICML`), shallower re-uploading avoids high-dimensional noise/generalization collapse.
   - **Negative/Failure Mode Identified:** On interlocking `moons` at `p=0.050`, fixed penalties ($\lambda_g=0.15, \lambda_d=0.10, \lambda_r=0.20$) over-prune CNOTs to zero, causing a statistically significant **`-0.0653` Macro F1 loss (`p_Holm=0.0234`)** that recovers to `0.9725` when resource penalties are removed.
3. **Formal & Empirical Proof of Single-Basis $ZZ$ Bell-State Parity Non-Identifiability:**
   Demonstrates theoretically and across `72` probe runs + `1,890` multi-channel experiments that single-basis $\langle Z_0 Z_1 \rangle$ parity probing is **`100%` blind to pure phase damping (`p_est = 0.0000`, `abs_error = 0.0500`)** and underestimates amplitude damping, causing `estimated_rule_based` to diverge (`0/90` match under phase damping). Empirically motivates validation-loss selection (`L_val(a; rho_p)`) or multi-basis tomography.
4. **Canonical ASAP DAG Resource Verification & Overhead Decomposition (`v2.0-canonical-dag`):**
   Proves how naive layer counting vs exact ASAP DAG scheduling changes budget feasibility (`4q L6_circular` depth `42 > 35`), and separates offline `12`-candidate library training cost (`tab11` median `908.19s`, active 4-seed mean `969.40s` vs `FixedDRQ_L4` `107.39s`) from pruned validation inference speedups (`0.425s` vs `2.429s` on `breast_cancer`).
5. **Honest Classical-Parity Benchmarking Under NISQ Constraints:**
   Benchmarks compact DRQ circuits directly against parameter-matched MLPs (`CompactMLP`), `StandardMLP`, `RandomForest`, `LogisticRegression`, `SVM_RBF`, and `51`-parameter `Tuned_RFF` Fourier baselines (`RahimiRecht2007`, `Knitter2026NFS`), confirming `H_2` (no classical performance claim exceeded) and reinforcing `Bowles2024` benchmarking standards.

---

## 2. Explicit Scope Exclusions (Zero Overclaiming)

This study explicitly **does NOT claim**: (i) quantum advantage over classical ML, (ii) universal non-inferiority across all noise regimes, (iii) untouched out-of-sample independence on non-42 `breast_cancer` seeds (`DATASET_SPLIT_OVERLAP_MATRIX.csv`), (iv) distinct algorithmic adaptivity for `estimated_noise_adaptive` (`450/450` identical to `objective_adaptive`), (v) end-to-end noisy/differentiable QAS training, (vi) live physical IBM QPU execution, or (vii) held-out `X_test, y_test` generalization prior to researcher approval.
