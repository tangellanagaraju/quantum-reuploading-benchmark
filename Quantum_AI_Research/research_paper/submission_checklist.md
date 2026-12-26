# Scientific Publication Submission Checklist

**Manuscript Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Author:** Tangella Nagaraju  
**Affiliation:** Department of Computer Science and Engineering, Specialized in Artificial Intelligence and Machine Learning  
**Target Publication Venues:** Quantum Science and Technology / IEEE Transactions on Quantum Engineering / Scientific Reports  

---

## 1. Compliance and Ethical Declarations

- [x] **Originality:** The work is entirely original, has not been published previously, and is not under consideration for publication elsewhere.
- [x] **Research Misconduct:** No data fabrication, falsification, or plagiarism. All prior works and theoretical foundations (e.g., Pérez-Salinas et al., Havlíček et al., Schuld et al.) are faithfully cited with valid Digital Object Identifiers (DOIs).
- [x] **Ethical Approval & Human Participants:** Not applicable. All experimental benchmarks utilize publicly accessible, de-identified secondary benchmark datasets (UCI Breast Cancer Wisconsin, Two Moons, Concentric Circles, Fisher's Iris, Wine, Sonar) that do not require institutional review board (IRB) ethical approval.
- [x] **Conflict of Interest:** The author declares no competing financial, professional, or personal interests that could influence or bias the work reported in this paper.
- [x] **Funding & Acknowledgements:** Research conducted independently under institutional academic guidance with no external commercial sponsorship biasing outcomes.

---

## 2. Scientific Reproducibility & Open Science

- [x] **Deterministic Random Seeding:** All experimental procedures, dataset splits (stratified 60/20/20 train/val/test), parameter initializations, and mini-batch shuffles are governed by 5 pre-registered random seeds (`[42, 123, 2024, 2025, 2026]`).
- [x] **Data Leakage Prevention:** All preprocessing scalers (MinMaxScaler to $[0, \pi]$) and dimensional reduction models (PCA) are fit strictly on the training partition and evaluated out-of-sample on validation and test partitions.
- [x] **Code Availability:** Complete implementation source code, PyTorch/PennyLane modules, simulation routines, and testing suites are open and organized in a modular structure:
  - `src/quantum_models/`
  - `src/hybrid_models/`
  - `src/noise_models/`
  - `src/adaptive_circuits/`
  - `src/preprocessing/`
- [x] **Automated Regression Suite:** 125 independent unit tests executed via Pytest with 100% passing status covering:
  - Mathematical foundations & partial trace
  - Quantum data encodings
  - Feature map symmetries and PSD kernel properties
  - Classical baselines and pipelines
  - Quantum baselines and hybrid gradient flow
  - Density matrix Kraus noise invariance at $p=0$
- [x] **Code Quality & Linting:** 0 violations reported by Ruff linter across `src`, `scripts`, and `tests`.
- [x] **Data & Artifact Availability:** All tabular results (`results/tables/*.csv`), raw logs (`results/raw/*.json`), and publication-grade vector graphics (`results/figures/*.{png,svg}`) are preserved with transparent generation scripts.

---

## 3. Physical Noise & Simulation Transparency

- [x] **Simulation Backend Disclosure:** Clearly explicitly stated that density matrix simulations are executed on mixed-state simulators (`pennylane.default.mixed`) using exact Kraus operator representations.
- [x] **Noise Channel Calibration:** Evaluated across Depolarizing, Amplitude Damping, and Phase Damping channels calibrated to error scales characteristic of contemporary superconducting transmon QPUs ($p \in [10^{-4}, 0.05]$).
- [x] **Physical QPU Validation Roadmap:** Hardware execution roadmap and cloud queue access protocol documented in Section VIII for execution on IBM Quantum systems (e.g., `ibm_brisbane`, `ibm_kyoto`).

---

## 4. Manuscript Formatting & Figures

- [x] **LaTeX Typesetting:** Full manuscript compiled via standard TeX distribution (`main.tex`) with IEEE/Springer template guidelines.
- [x] **High-Resolution Figures:** All figures generated at 300 DPI PNG format and vector SVG format:
  - Circuit architectures
  - Quantum kernel Gram matrices
  - Learning curves (VQC vs DRQ)
  - Depth vs performance Pareto profiles
  - Noise resilience curves across Kraus error rates
  - Entanglement topology ablation
  - Multi-objective Pareto frontiers
- [x] **Mathematical Rigor:** Formal theorems, Fourier series expansions, Kraus superoperator definitions, and parameter-shift equations fully derived with consistent mathematical notation.
- [x] **Synchronized Bibliography:** 45 curated, authenticated references verified via Crossref in `references.bib`.

---

**Signed on behalf of the research project:**  
*Tangella Nagaraju*  
M.Tech Data Science (2025–2027), Teaching Assistant CSE (AI & ML)  
Date: November 30, 2026
