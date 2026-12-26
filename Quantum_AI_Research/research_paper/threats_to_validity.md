# Threats to Validity and Research Limitations

**Researcher:** Tangella Nagaraju  
**Research Title:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Proposed Architecture:** NA-ADR-HQNN

---

## 1. Internal Validity

- **Data Leakage Mitigation:** Preprocessing (MinMax angle scaling to $[0, \pi]$ and PCA dimensionality reduction) was strictly fit on training data splits only and applied downstream to validation and sealed test sets. Unit tests (`test_data_loader.py`) explicitly enforce zero statistical leakage.
- **Matched Experimental Design:** All models were evaluated on identical stratified splits across 5 fixed random seeds (`[42, 123, 2024, 2025, 2026]`), controlling for initialization variance.
- **Hyperparameter Tuning:** Classical baselines were tuned via Optuna cross-validation, while quantum model parameters were optimized via Adam under identical learning rates and epoch budgets.

---

## 2. External Validity

- **Benchmark Dataset Scope:** Evaluated primarily on Wisconsin Breast Cancer (real-world clinical diagnostic data) and Two Moons (synthetic non-linear boundary). While widely accepted in early-stage QML literature, generalizability to high-dimensional image or natural language data remains an open question for future scaled quantum hardware.
- **Qubit Counts:** Experiments were constrained to $n \in \{2, 4, 6, 8\}$ qubits due to exponential density matrix simulation memory scaling ($2^{2n}$ complex entries). Physical scaling to $>50$ qubits will require physical quantum processors.

---

## 3. Construct Validity

- **Physical Noise Modeling:** Noise was simulated using open-system Kraus operator channels (depolarizing, amplitude damping, phase damping, and readout error) implemented on PennyLane's `default.mixed` density matrix simulator. While Kraus superoperators capture Markovian device physics accurately, non-Markovian memory effects, cross-talk, and drift present in physical transmon hardware were not dynamically simulated.
- **Noise Estimation Assumption:** The adaptive controller assumes an estimated noise rate $\hat{p}$ within $\pm 20\%$ accuracy (available via standard randomized benchmarking). Robustness to higher estimation noise was validated in Figure 20.

---

## 4. Statistical Conclusion Validity

- **Statistical Power:** With $S = 5$ independent seeds and $M = 6$ noise conditions ($N = 30$ paired evaluations per comparison), statistical power is sufficient to detect large effect sizes ($|d_z| \ge 0.8$), but borderline for detecting subtle differences ($|d_z| < 0.2$).
- **Multiplicity Adjustments:** Family-Wise Error Rate (FWER) was controlled using Holm-Bonferroni corrections to prevent inflated Type I false positives.
