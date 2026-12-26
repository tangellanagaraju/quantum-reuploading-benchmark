# Final Scientific Research Limitations (`FINAL_RESEARCH_LIMITATIONS.md`)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-03

---

1. **Premature CNOT Over-Pruning Under Fixed Complexity Penalties:**  
   With frozen penalty weights $(\lambda_g=0.15, \lambda_d=0.10, \lambda_r=0.20)$, `objective_adaptive` over-prunes essential CNOT entanglement on `banknote_authentication` (`p=0.010–0.050`: `-0.0825` F1 at `p=0.01–0.02`, NB $p_{\text{Holm}} \le 0.0052$) and `moons` (`p=0.050`: `-0.0752` F1, $p_{\text{Holm}}=0.0366$). Avoiding this requires entanglement-aware or validation-thresholded constraints evaluated in a future pre-registered protocol.
2. **No Quantum Accuracy Advantage Over Strong Classical Pipeline Baselines:**  
   Held-out `SVM_RBF` (`0.9981` Banknote, `0.9850` Circles, `0.9746` BC Full) and `51`-parameter `Tuned_RFF` (`0.9978` Banknote, `0.9825` Moons) match or outperform all 2-qubit and 4-qubit DRQ circuits at substantially lower training cost (`~2.3–4.2s` vs `~197–2,355s` clean 12-circuit quantum library search).
3. **Offline Search Computational Overhead vs. Online Inference Gain:**  
   Selecting per-noise architectures requires pre-training `12` quantum candidate circuits (`clean active-CPU median = 2,355.00s` on Banknote `n=7`, `908.19s` on BC `n=4`) plus noisy validation evaluations; deployment inference speedup (`5.40s -> 0.87s` on Banknote test; `2.12s -> 0.34s` on BC test) only amortizes this cost across high-volume repeated inference.
4. **No Physical IBM QPU Execution & Assumed Transmon Noise Model:**  
   Hardware-inspired results (`tab12_final_hardware_inspired_test.csv`) are exact Qiskit Aer `density_matrix` simulations under assumed transmon parameters ($T_1=50\mu\text{s}, T_2=70\mu\text{s}, p_{\mathrm{CX}}=0.010$) rather than live hardware queue runs, and single-qubit gate counts/measurement calibrations vary across real backends.
5. **Single-Basis $ZZ$ Bell Probe Channel Non-Identifiability:**  
   The $\langle Z_0 Z_1 \rangle$ Bell probe vanishes identically for pure dephasing (`phase_damping`), making external heuristic channel estimation incomplete without multi-basis ($XX/YY/ZZ$) tomography.
6. **Historical Overlap & Repeated-Holdout Dependency:**  
   `breast_cancer` (`N=569`) exhibits `50/114` (`43.86%`) test overlap in `seed=42` and `13–25/114` (`11.40%–21.93%`) in non-`42` seeds against historical Phase 4 test data and is strictly restricted to *exploratory* status; `banknote_authentication` (`N=1,348`, zero historical exposure) requires Nadeau–Bengio variance correction due to `60/20/20` corpus resampling across `10` seeds.
7. **Small-Qubit ($2q, 4q$) & Low-Dimensional PCA Regime:**  
   Benchmarks cover $n_q \in \{2, 4\}$ qubits (`4D` exact Banknote features, `2D` synthetics, and `30D -> PCA-4` Breast Cancer compression); behavior at larger qubit widths ($n_q \ge 8$) where barren plateaus and readout crosstalk intensify remains untested.
