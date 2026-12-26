# Scientific Reproducibility Guide

**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks  
**Principal Investigator:** Tangella Nagaraju  
**Environment:** Python 3.14.10, PennyLane 0.45.1, Qiskit 2.6.2, Qiskit Aer 0.18.4, PyTorch 2.15.0+cpu  

## 1. Quick Reproduction Steps
```powershell
# 1. Activate Virtual Environment
.\.venv\Scripts\Activate.ps1

# 2. Run Pre-registered Test Suite (235 tests)
python -m pytest tests/

# 3. Re-run Classical & Quantum Baselines
python scripts/run_final_experiments.py

# 4. Re-run Hardware Transpilation & Simulation
python scripts/transpile_quantum_circuits.py
python scripts/run_hardware_validation.py

# 5. Re-generate Publication Tables & Figures
python scripts/generate_publication_tables.py
python scripts/generate_publication_figures_suite.py
python scripts/generate_hardware_figures.py
```

## 2. Frozen Random Seeds
All dataset splits, weight initializations, and noise channel evaluations use deterministic seeds: `[42, 123, 2024, 2025, 2026]`.
