# Quantum AI Research Repository

**Working Paper Title:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Research Domain:** Quantum Artificial Intelligence / Quantum Machine Learning (QML)  

---

## Project Overview

This repository houses a reproducible, hypothesis-driven research program investigating whether noise-aware adaptive data re-uploading and circuit-depth selection can improve the trade-off between predictive performance, quantum noise robustness, circuit trainability, two-qubit gate count, circuit depth, and measurement overhead compared with fixed-depth quantum neural networks and properly tuned classical baselines.

All conclusions will be strictly grounded in controlled experiments, paired statistical testing, and verified literature.

---

## Repository Structure

```text
Quantum_AI_Research/
├── configs/                # YAML experiment configurations (baselines, quantum, noise, adaptive)
├── data/                   # Raw and processed benchmark datasets (uncommitted large files)
├── docs/                   # Installation guide, roadmap, math notes, architecture, research diary
├── experiments/            # Experiment runner modules organized by study phase
├── literature_review/      # Search protocol, literature matrix CSV, BibTeX, gap analysis
├── notebooks/              # Progressive pedagogical & exploratory Jupyter notebooks (01-10)
├── research_paper/         # Manuscript sections (Markdown + LaTeX) and verified references.bib
├── results/                # Raw logs, summary tables, publication figures, checkpoints
├── scripts/                # CLI utilities (verify_setup, bell_state_experiment, runners)
├── src/                    # Modular Python source package
└── tests/                  # Unit and integration tests (pytest)
```

---

## Environment Setup

See [docs/installation.md](docs/installation.md) for full hardware audit, compatible package versions, and setup steps.

Quick verification using the project virtual environment:

```powershell
.\.venv\Scripts\python.exe scripts\verify_setup.py
```

Run tests and linting:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src scripts tests
```

---

## Current Status

Track live phase milestones, session logs, and next steps in [RESEARCH_PROGRESS.md](RESEARCH_PROGRESS.md) and [docs/research_diary.md](docs/research_diary.md).

