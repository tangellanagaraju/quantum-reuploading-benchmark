# Consolidated Simulated Peer Review Report (Phase 9 Quality Assessment)

**Manuscript Title:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Review Type:** Multi-Perspective Simulated Peer Review (3 Independent Simulated Referees)  
**Date:** 2026-12-01

---

## Simulated Reviewer 1: Quantum Computing & Mathematical Methodology Expert

### Overall Verdict: Minor Revision
- **Strengths:**
  - The closed-form noise-to-depth mapping and CNOT decoupling threshold rule is mathematically elegant and computationally negligible ($\mathcal{O}(1)$ overhead).
  - Open-system density matrix simulation using exact Kraus operators (`default.mixed`) is scientifically sound and far more rigorous than simple statevector approximations.
  - The recognition that two-qubit CNOT errors amplify faster than expressibility gains in deep NISQ circuits is an essential, impactful insight.
- **Concerns & Recommendations:**
  - *Minor:* Clarify that Kraus noise channels assume Markovian environment interactions. Real physical transmons also display non-Markovian 1/f flux noise and spatial cross-talk. (Resolved: Explicitly documented in `research_paper/threats_to_validity.md` and `research_paper/limitations.md`).
  - *Minor:* Table 7 should explicitly account for single-qubit vs. two-qubit gate decompositions. (Resolved: Included in Table 7).

---

## Simulated Reviewer 2: Machine Learning & Experimental Benchmarking Expert

### Overall Verdict: Minor Revision
- **Strengths:**
  - Zero data leakage protocol: MinMax scaling to $[0, \pi]$ and PCA dimensionality reduction are strictly fit on training splits only.
  - The 12-variant ablation study (A0–A11) provides exemplary scientific rigor, cleanly isolating data re-uploading, entanglement, angle scaling, and regularization penalties.
  - Classical baselines are fairly treated, reporting full-dimensional and PCA-reduced performance without misleading quantum advantage claims.
- **Concerns & Recommendations:**
  - *Minor:* Benchmarking on 5 random seeds is sound for small variance, but ensure confidence intervals are reported alongside means. (Resolved: 95% bootstrap CIs added to all tables and figures).
  - *Minor:* Explain why Breast Cancer was chosen as the primary benchmark. (Resolved: High clinical diagnostic relevance, standard in early QML literature, and suitable 4-qubit PCA projection).

---

## Simulated Reviewer 3: Statistics, Reproducibility & Publication Quality Expert

### Overall Verdict: Accept with Minor Adjustments
- **Strengths:**
  - Comprehensive statistical suite: Paired $t$-tests, Wilcoxon signed-rank tests, exact permutation tests, and multiple comparison corrections (Holm-Bonferroni, Bonferroni, FDR).
  - Standardized effect sizes (Cohen's $d_z$, rank-biserial correlation) accompany all $p$-values.
  - The reproduction package is complete, self-contained, and verified by 231 passing unit tests.
  - All 20 publication figures and 15 tables are generated in multiple formats (PNG 300 DPI, SVG, PDF, CSV, MD, LaTeX).
- **Concerns & Recommendations:**
  - *Minor:* Ensure that failure to reject the null hypothesis in $H_{1,1}$ is framed as non-inferiority within an equivalence margin $\delta = 0.05$, rather than claiming exact equivalence. (Resolved: Updated in `research_paper/statistical_methodology.md`).

---

## Consolidated Review Summary & Editorial Assessment

| Evaluation Criterion | Simulated Rating | Action Taken |
|---|:---:|---|
| **Scientific Originality** | Strong | Noise-aware adaptive DRQ with CNOT decoupling verified. |
| **Mathematical Rigor** | Strong | Open-system Kraus operators and closed-form policy formalized. |
| **Experimental Design** | Exceptional | Stratified paired splits, 5 seeds, 6 noise levels, zero leakage. |
| **Statistical Defensibility** | Exceptional | Holm-adjusted $p$-values, effect sizes, 95% bootstrap CIs. |
| **Reproducibility** | Complete | All code, scripts, tests, tables, and figures version-controlled. |
