# Research Gap & Novelty Analysis

> **Status:** Initial gap analysis based on verified abstracts of 12 papers (Phase 2).
> Do NOT claim final novelty until Phase 5 (~50-paper review) and Phase 6 comparative analysis
> are complete. All claims below are **working hypotheses** derived from verified abstracts only.

---

## 1. Summary of Identified Research Gaps

Based on the 12 verified papers, the following research gaps are identified:

### Gap 1: No Noise-Aware Adaptive Data Re-Uploading
**Evidence from literature:**
- Pérez-Salinas et al. (2020) introduced data re-uploading for universal quantum classification
  but studied only **fixed numbers of re-uploading layers** with **no noise analysis**.
- Schuld et al. (2021) proved that more re-uploading layers = richer Fourier spectrum,
  but did **not study how noise degrades the Fourier spectrum with depth**.
- **Gap:** No prior work selects the number of data re-uploading layers adaptively based on
  measured or estimated noise conditions.

### Gap 2: No Combined Resource Metric for QML Benchmarking
**Evidence from literature:**
- Du et al. (2022) proposed Quantum Architecture Search (QAS) balancing noise and expressivity,
  but reported no **unified resource metric** combining: gate count + circuit depth + shot
  overhead + noise robustness in a single formalized score.
- Bowles et al. (2024) systematically benchmarked 12 QML models but studied **only ideal
  noise-free simulation** — no noise-level-conditioned comparison.
- **Gap:** A combined, normalized resource metric for noise-aware QML benchmarking does not
  exist in the literature.

### Gap 3: Unfair Classical Baselines in QML Studies
**Evidence from literature:**
- Huang et al. (2021) showed that classical models often match quantum models on data tasks,
  specifically when comparisons are made on **quantum-tailored datasets** or without
  parameter-matching.
- Bowles et al. (2024) independently confirmed that out-of-the-box classical ML consistently
  outperforms quantum classifiers.
- **Gap:** Most prior QML papers do **not** include parameter-matched classical baselines
  (same number of learnable parameters as the quantum circuit).

### Gap 4: No Noise-Level-Conditioned Circuit Architecture Selection
**Evidence from literature:**
- Wang et al. (2021) proved that noise causes barren plateaus when circuit depth grows
  linearly with qubit count, but proposed **no concrete mitigation strategy** via circuit
  depth selection.
- Bilkis et al. (2023) proposed Variable Ansatz (VAns) that dynamically prunes gates,
  but applied it **only to VQE/chemistry tasks**, not to data re-uploading QNN classification,
  and without systematic noise-level sweeps.
- **Gap:** No work selects circuit depth based on a feedback loop from noise estimation,
  for data re-uploading QNNs specifically.

### Gap 5: Lack of Noise Robustness Benchmarking for Data Re-Uploading Models
**Evidence from literature:**
- All major data re-uploading papers (Pérez-Salinas 2020, Schuld 2021) used **ideal simulators
  only**. None studied performance degradation under realistic noise.
- Mari et al. (2020) used real hardware but focused on transfer learning, not on systematic
  noise benchmarking of data re-uploading.
- **Gap:** The noise robustness curve (accuracy vs. noise probability) for data re-uploading
  QNNs has not been systematically established.

---

## 2. Novelty Comparison Table

> **Important disclaimer:** These are working hypotheses based on abstract-level literature
> review. Full-text extraction (Phase 5) may reveal relevant prior work that partially
> addresses these gaps. Claims of novelty are **unverified** until Phase 6.

| Prior Work | Methodology | Key Limitation | Our Proposed Modification | Potential Novel Contribution | Supporting Evidence |
|:---|:---|:---|:---|:---|:---|
| Pérez-Salinas et al. 2020 | Fixed-depth data re-uploading; ideal simulation | No noise analysis; fixed layer count | Adaptive re-uploading depth conditioned on noise level | First noise-aware adaptive data re-uploading framework | Gap 1; Gap 5 |
| Schuld et al. 2021 | Fourier analysis of encoding depth; ideal | No noise impact on Fourier spectrum | Study Fourier degradation under noise vs. re-uploading depth | Empirical characterization of noise-Fourier tradeoff | Gap 1; Gap 5 |
| Wang & Coles 2021 | Proof of noise-induced barren plateaus | No mitigation strategy; no classification | Shallow adaptive circuit selection to avoid NIBPs | Empirical validation of NIBP avoidance via adaptive depth | Gap 4; Gap 1 |
| Du et al. 2022 | Quantum Architecture Search (QAS) | No data re-uploading; no combined resource metric | QAS extended with re-uploading + resource metric | Noise-aware adaptive QAS for re-uploading QNNs | Gap 1; Gap 2 |
| Bilkis et al. 2023 | Variable Ansatz (VAns) for VQE | Chemistry only; no classification; no systematic noise | VAns-style adaptation for QNN classification under noise | First systematic noise benchmarking of variable-structure re-uploading QNNs | Gap 4; Gap 5 |
| Bowles et al. 2024 | Systematic QML benchmarking (12 models, ideal) | No noise; no noise-conditioned comparison | Add noise-level sweep; use parameter-matched classical baselines | First noise-level-conditioned benchmarking study with fair baselines | Gap 2; Gap 3 |
| Huang et al. 2021 | Classical vs. quantum ML comparison | Quantum-advantaged datasets; ideal simulation | Standard datasets; noise-level comparison; parameter-matched classical | Fair benchmarking methodology under realistic noise | Gap 3; Gap 2 |

---

## 3. Summary of Proposed Novelty (Working Hypothesis)

The proposed research is hypothesized to be novel in the following **combination** of aspects:

1. **Noise-aware adaptive data re-uploading**: dynamically selecting the number of
   data re-uploading layers based on estimated or simulated noise level — not studied in
   any verified prior work.

2. **Combined resource metric**: formalizing a unified metric over circuit depth,
   two-qubit gate count, shot count, fidelity, and classification accuracy — not
   formally defined in prior work.

3. **Systematic noise benchmarking of data re-uploading QNNs**: the first controlled
   noise sweep (5 noise types × 6 noise levels) for data re-uploading QNNs with
   fair parameter-matched classical baselines.

4. **Resource-constrained comparison**: evaluation under explicit computational
   resource budgets (gate count ceiling, shot budget) — not standard in prior QML papers.

> These novelty claims must be re-evaluated after full Phase 5 literature review
> (target: 40-50 papers) using full-text extraction where available.

---

## 4. Next Steps for Literature Review

- **Phase 5**: Extend to 40–50 papers; include recent 2023–2026 work on:
  - Noise-adaptive VQAs
  - Resource-efficient QML
  - Quantum circuit depth optimization
  - Data encoding comparison studies
- **Phase 6**: Full novelty comparison table with full-text evidence.
- **Decision point**: After Phase 5, finalize research title and confirm novelty.
