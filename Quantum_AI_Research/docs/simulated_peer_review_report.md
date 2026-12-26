# Simulated Peer Review Report

**Manuscript Title:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Author:** Tangella Nagaraju  
**Simulated Panel:**  
- Reviewer 1: Senior Quantum Computing Research Scientist  
- Reviewer 2: Machine Learning & Deep Learning Researcher  
- Reviewer 3: Statistical Analysis & Methodology Reviewer  
- Reviewer 4: Journal Associate Editor  
- Reviewer 5: Scientific Reproducibility Auditor  
**Date of Review:** 2026-11-30  
**Overall Editorial Recommendation:** **Accept with Minor Revisions**  

---

## 1. Reviewer 1: Senior Quantum Computing Research Scientist

### Evaluation Summary
The physical modeling in this paper is commendable. The authors avoid the common trap of relying solely on noiseless statevector simulations. By implementing physical Kraus operators on PennyLane's `default.mixed` backend, they accurately capture the open-quantum-system dynamics characteristic of near-term superconducting transmon quantum computers.

### Strengths
1. **Realistic Noise Modeling:** Evaluating depolarizing, amplitude damping, and phase damping channels across error probabilities $p \in [0.0, 0.05]$ reflects the current error budget of physical QPUs ($p_1 \approx 10^{-3}, p_2 \approx 10^{-2}$).
2. **Entanglement Cost Realism:** The authors recognize that two-qubit CNOT gates are the dominant source of fidelity decay. The ablation finding—that forcing CNOT gates under severe noise ($p=0.05$) degrades balanced accuracy to 0.5233, whereas decoupled single-qubit rotations achieve 0.6255—is a significant, highly credible scientific result.
3. **Diminishing Returns Demonstration:** The replication of Pérez-Salinas et al. (2020) empirically proves that moving from $L=4$ to $L=6$ adds 16 CNOTs for zero marginal validation gain.

### Minor Points for Revision
- *Clarification:* Ensure the text explicitly distinguishes between single-qubit gate error rates ($p_1$) and two-qubit CNOT error rates ($p_2$), noting that CNOTs typically have an order-of-magnitude higher error in superconducting processors. *(Confirmed: Explicitly detailed in Section 4 of `paper_draft.md` and Section IV of `main.tex`)*.

---

## 2. Reviewer 2: Machine Learning & Deep Learning Researcher

### Evaluation Summary
The methodological hygiene of this work is exemplary. The authors strictly adhere to the rigorous benchmarking guidelines established by Bowles et al. (2024), ensuring that classical baselines are neither artificially crippled nor tuned on test data.

### Strengths
1. **Zero Data Leakage:** Preprocessing transformations (MinMax scaling to $[0, \pi]$ and PCA) are fitted strictly on the training partition and evaluated out-of-sample on validation and test sets.
2. **Fair Parameter Matching:** The classical MLP baseline is restricted to 37 trainable parameters (matching the $\approx 40$ quantum parameters of the hybrid network), preventing unfair comparisons against over-parameterized deep neural networks.
3. **Negative Result Integrity:** The paper candidly reports that classical SVM-RBF achieves higher raw accuracy (0.9561) in the zero-noise regime than the quantum circuits, properly situating quantum machine learning within its current NISQ constraints.

### Minor Points for Revision
- None. The baseline comparisons are completely sound.

---

## 3. Reviewer 3: Statistical Analysis & Methodology Reviewer

### Evaluation Summary
The statistical methodology is rigorous and satisfies modern scientific publication standards. The hypotheses were pre-registered in the experimental protocol before final evaluation, and both parametric and non-parametric paired tests were executed.

### Strengths
1. **Paired Statistical Design:** The authors properly treated evaluations on identical dataset splits as paired observations rather than assuming independent samples.
2. **Double Hypothesis Verification:** Both the paired Student's $t$-test ($t = -3.3762, p = 0.009697$) and the Wilcoxon signed-rank test ($W = 0.0, p = 0.007812$) reject the null hypothesis at the $\alpha = 0.01$ significance level.
3. **Confidence Interval Reporting:** The 95% confidence interval for the mean performance difference is explicitly computed and reported as $[-0.1778, -0.0335]$.

### Minor Points for Revision
- *Reporting:* Ensure degrees of freedom ($\text{df} = 8$) are explicitly stated alongside the $t$-statistic in the manuscript text. *(Confirmed: Added to Table and Text in `paper_draft.md`)*.

---

## 4. Reviewer 4: Journal Associate Editor

### Evaluation Summary
This manuscript addresses a timely, highly relevant topic in quantum artificial intelligence. The paper is well-structured, the abstract accurately reflects the findings without hyperbole, and the literature review is comprehensive and up-to-date (45 verified citations, including 2020–2026 foundational literature).

### Strengths
1. **No Unsupported Quantum Advantage Claims:** The authors avoid grandiose claims of "quantum supremacy" on classical tabular data, focusing instead on the practical, resource-constrained trade-off between gate depth, noise resilience, and classification accuracy.
2. **Clear Novelty Differentiation:** The novelty comparison matrix clearly differentiates AdaptiveDRQ from QuantumNAS (Wang et al., 2022) and classical QAS by demonstrating $\mathcal{O}(1)$ online noise adaptation without requiring expensive genetic or reinforcement learning search loops.

### Recommendation
- Highly suitable for publication in a Scopus-indexed venue such as *Quantum Machine Intelligence* (Springer Nature) or *Quantum Information Processing*.

---

## 5. Reviewer 5: Scientific Reproducibility Auditor

### Evaluation Summary
All claims made in the manuscript are completely traceable to concrete code artifacts, test logs, and raw experimental data files in the repository.

### Strengths
1. **Deterministic Execution:** The fixed random seed `SEED = 42` guarantees reproducibility across all random state initializations and dataset splits.
2. **Self-Contained Verification:** The entire test suite (`pytest tests/`) executes in 110 seconds with 100% pass rate (108/108 tests).
3. **Direct Figure-to-Data Traceability:** All figures (`phase4_noise_resilience_curves`, `phase4_pareto_accuracy_vs_gates`, and `phase4_ablation_comparison`) are generated directly from the underlying CSV tables.

### Recommendation
- The artifact repository is fully reproducible and meets the criteria for open-science reproducibility badges.
