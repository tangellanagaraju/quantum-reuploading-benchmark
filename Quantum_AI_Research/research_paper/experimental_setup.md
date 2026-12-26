# Experimental Setup & Configuration (Phase 8 Benchmarks)

**Researcher:** Tangella Nagaraju  
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Protocol Version:** 2.0.0-frozen  
**Frozen Commit:** `da79153`  

---

## 1. Hardware & Simulation Environment

- **Host Processor:** 8 Logical CPU Cores, 16.0 GB System RAM.
- **Operating System:** Windows 11 Enterprise x64.
- **Python Environment:** Python 3.14.10 Virtual Environment (`.venv`).
- **Quantum Machine Learning Framework:** PennyLane 0.45.1.
  - **Clean Statevector Device:** `default.qubit` (analytic gradient backpropagation via PennyLane C++ engine).
  - **Noisy Mixed-State Device:** `default.mixed` (exact Kraus operator density matrix simulation).
- **Classical ML Stack:** PyTorch 2.15.0+cpu, Scikit-Learn 1.8+, NumPy 2.5.5, SciPy 1.15.2.

---

## 2. Dataset Benchmarks & Leakage-Free Partitions

All datasets are strictly partitioned using a stratified 60/20/20 split:
1. **Breast Cancer Wisconsin Diagnostic:**
   - 569 samples, 30 continuous clinical features.
   - PCA reduction to 4 components preserving $> 85\%$ variance.
   - Training partition: 341 samples ($60\%$).
   - Validation partition: 114 samples ($20\%$, used exclusively for hyperparameter tuning and architecture selection).
   - Sealed Held-Out Test partition: 114 samples ($20\%$, completely isolated).
2. **Scikit-Learn Make-Moons:**
   - 300 non-linearly separable samples, 2 geometric coordinates, noise $\sigma = 0.20$.
   - Training partition: 180 samples ($60\%$).
   - Validation partition: 60 samples ($20\%$).
   - Sealed Held-Out Test partition: 60 samples ($20\%$).

### Leakage-Free Preprocessing Rules
- `MinMaxScaler` and `PCA` transformers are fitted strictly on training data.
- Feature values for quantum circuits are scaled to $[0, \pi]$.
- Test split labels are never accessed during model development or architecture selection.

---

## 3. Physical Noise Conditions

Noise is systematically simulated via Kraus superoperators:
- **Depolarizing Noise Continuum:** $p \in \{0.000, 0.001, 0.005, 0.010, 0.020, 0.050\}$.
- **Thermal Relaxation ($T_1/T_2$):** Calibrated to IBM transmon hardware ($T_1=50\,\mu\mathrm{s}, T_2=70\,\mu\mathrm{s}, \tau_g^{(1)}=50\,\mathrm{ns}, \tau_g^{(2)}=300\,\mathrm{ns}$).
- **Classical SPAM Readout Errors:** Symmetric confusion matrix with $p_{01} = p_{10} = 0.02$.

---

## 4. Multi-Objective Resource Constraints

Hard budget boundaries prevent resource inflation on physical NISQ hardware:
- $D_{\max} = 30$ (Maximum logical circuit depth).
- $G_{\max} = 18$ (Maximum two-qubit CNOT gates).
- $P_{\max} = 60$ (Maximum variational parameters).
- Multi-objective penalty weights: $\lambda_g = 0.15, \lambda_d = 0.10, \lambda_r = 0.20$.
