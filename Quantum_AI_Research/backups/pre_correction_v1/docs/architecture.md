# Software & Experimental Architecture

**Working Paper Title:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Last Updated:** Phase 3 Completion (2026-11-30)

---

## 1. Modular Repository Layout

```
Quantum_AI_Research/
├── configs/                   # Experiment hyperparameters, noise configurations
│   ├── baseline.yaml
│   ├── quantum.yaml
│   ├── noise.yaml
│   └── adaptive.yaml
├── data/                      # Structured dataset pipeline
│   ├── raw/                   # Raw downloaded / synthetic datasets
│   └── processed/             # Leakage-free preprocessed [0, pi] arrays (.npy) + metadata (.json)
├── docs/                      # Scientific documentation & research logs
│   ├── architecture.md        # System architecture and dataflow
│   ├── research_diary.md      # Chronological research session logs
│   ├── research_roadmap.md    # Multi-phase master research roadmap
│   └── mathematical_notes.md  # Detailed mathematical derivations
├── experiments/               # Standalone verified experiment scripts
│   ├── task4_perez_salinas_replication.py
│   ├── task5_hqcnn_experiment.py
│   └── task6_noise_trainability_analysis.py
├── literature_review/         # Comprehensive scientific bibliography & novelty audit
│   ├── literature_matrix.csv  # 45 verified papers mapped across 20 attributes
│   ├── references.bib         # BibTeX references with verified DOIs
│   ├── novelty_comparison.csv # 10 closest competitors compared across 11 dimensions
│   ├── research_gaps.md       # 5 identified scientific research gaps
│   └── search_protocol.md     # Documented literature search protocol
├── notebooks/                 # 11 publication-grade Jupyter notebooks (75/75 passing cells)
│   ├── 01_mathematical_foundations.ipynb
│   ├── 02_quantum_fundamentals.ipynb
│   ├── 03_quantum_gates.ipynb
│   ├── 04_quantum_entanglement.ipynb
│   ├── 05_quantum_noise_basics.ipynb
│   ├── 05_quantum_algorithms.ipynb
│   ├── 06_quantum_data_encoding.ipynb
│   ├── 07_quantum_machine_learning.ipynb
│   ├── 08_quantum_neural_networks.ipynb
│   ├── 09_quantum_noise.ipynb
│   └── 10_adaptive_quantum_circuits.ipynb
├── research_paper/            # Publication manuscript artifacts
│   ├── mathematical_background.md
│   ├── proposed_methodology.md
│   ├── experimental_protocol.md
│   ├── proposal.md
│   └── paper_draft.md
├── results/                   # Experimental artifacts & figures
│   ├── figures/               # 300 DPI PNG and publication-grade SVG figures
│   ├── tables/                # Benchmark result tables (CSV)
│   └── logs/                  # Execution traces and telemetry
├── src/                       # Production core modules
│   ├── adaptive_circuits/     # Adaptive depth and noise probe logic
│   ├── classical_models/      # Parameter-matched MLPs, SVM, RF baselines
│   ├── preprocessing/         # Stratified splitters and leakage-free scalers
│   ├── quantum_models/        # VQC, DRQ, QSVM architectures
│   └── utils/                 # Math foundations, plotting, and seed control
└── tests/                     # Automated pytest verification suite (108 tests passing)
```

---

## 2. Experimental Dataflow

```mermaid
flowchart TD
    A["Classical Data (Raw Features)"] --> B["Leakage-Free Preprocessing (Fit on Train Only, Scale to [0, π])"]
    B --> C["Train / Val / Test Splits"]
    
    subgraph S1 ["Phase 3 — Task 4: Pérez-Salinas 2020 DRQ"]
        C --> D["Data Re-Uploading Classifier (L in {1, 2, 4, 6})"]
        D --> D1["Learning Curves & 2D Decision Boundaries"]
    end

    subgraph S2 ["Phase 3 — Task 5: Hybrid HQCNN Pipeline"]
        C --> E["Classical Linear Pre-Layer (R^d -> [-π, π])"]
        E --> F["4-Qubit PQC (RY/RZ Rotations + Circular CNOTs)"]
        F --> G["Local Expectation Measurements (<Z_i> across 4 qubits)"]
        G --> H["Classical Linear Post-Layer -> Logits"]
        H --> H1["Compared against Parameter-Matched Classical MLP"]
    end

    subgraph S3 ["Phase 3 — Task 6: Noise & Trainability Analysis"]
        I["Noisy Density Matrix Simulation (default.mixed)"] --> J["Kraus Channels (Depolarizing, Amplitude Damping, Phase Damping)"]
        J --> K["Gradient Variance Scaling Var[∂L/∂θ] across p and L"]
        K --> K1["Verification of Noise-Induced Barren Plateaus (NIBP)"]
    end
```

---

## 3. Technology Stack & Frameworks

- **Simulation Backends:** PennyLane (`default.qubit` for exact statevector backpropagation, `default.mixed` for density-matrix Kraus noise modeling), Qiskit Aer (`AerSimulator`).
- **Deep Learning Interface:** PyTorch (`torch.nn.Module`, autograd backpropagation, parameter-shift bridge).
- **Machine Learning & Preprocessing:** Scikit-Learn (`StandardScaler`, `MinMaxScaler`, `PCA`, metrics suite).
- **Visualization:** Matplotlib (`Agg` backend), Seaborn (publication color palettes).
- **Quality & Verification:** Pytest (108 tests passing), Ruff linter (0 errors).
