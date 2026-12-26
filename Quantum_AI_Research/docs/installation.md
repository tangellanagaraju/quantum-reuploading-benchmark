# Installation & Reproducible Environment Guide

## 1. Audited Target Hardware & Software

- **OS:** Windows 11 x64 (`Windows-11-10.0.26300-SP0`)
- **CPU:** `Intel(R) Core(TM) i5-8265U CPU @ 1.60GHz` (4 physical cores, 8 logical processors)
- **RAM:** 15.87 GiB total
- **GPU:** None (CPU-only execution; `torch.cuda.is_available() == False`)
- **Python (`.venv`):** Python `3.14.10`
- **Package Manager:** `uv 0.9.12` / `pip`
- **Version Control:** `git 2.56.0.windows.4`

## 2. Virtual Environment Setup

Create or activate the isolated `.venv` in the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install pinned runtime and development dependencies:

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt -r requirements-dev.txt
```

Optional packages (install only when needed in later phases):
- `xgboost` (tabular classical GBDT comparison in Phase 9)
- `mlflow` (if centralized tracking server/UI is added)
- `qiskit-ibm-runtime` (Phase 16 physical IBM Quantum hardware validation)

## 3. Environment Verification

Run the automated verification script:

```powershell
.\.venv\Scripts\python.exe scripts\verify_setup.py
```

This checks Python version, imports, PennyLane (`default.qubit`, `lightning.qubit`), Qiskit & Qiskit Aer, PyTorch CPU tensor ops, SciPy/Statsmodels/Optuna/Seaborn, and writes a reproducible environment snapshot to `results/logs/environment_snapshot.json`.

## 4. Simulator Resource Guidelines

On a 4-core / 8-thread CPU with 15.87 GiB RAM:
- **Statevector simulation:** 4–8 qubits are practical for multi-seed hybrid training loops.
- **Density-matrix noisy simulation:** 4–6 qubits are fast; 8 qubits should use targeted subsets or shot-based trajectory simulation.
- Keep parallel worker counts conservative (`n_jobs=1` or `2`) when background memory usage is high.

