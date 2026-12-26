# Physical Quantum Hardware Limitations and Scientific Transparency

**Author:** Tangella Nagaraju  
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study

---

## 1. Experimental Validation Modality Disclosure

In accordance with strict scientific integrity principles and journal reporting standards, we explicitly disclose the experimental modality utilized for Phase 10 validation:

- **Primary Modality:** **Option B — Hardware-Calibrated Open-System Simulation** utilizing Qiskit Aer's Lindbladian master equation solver and realistic noise models parameterized by the physical calibration data of the IBM Quantum Eagle r3 transmon processor.
- **Physical Transpilation:** All quantum circuits were fully compiled into native hardware basis gates ($\{\mathrm{rz}, \mathrm{sx}, \mathrm{x}, \mathrm{cx}, \mathrm{id}\}$) conforming to physical nearest-neighbor coupling graphs ($\mathcal{E}_{\mathrm{coupling}} = \{(0, 1), (1, 2), (2, 3)\}$).
- **Physical Cloud Execution:** Direct cloud QPU queue execution was bypassed in accordance with project constraints to guarantee reproducible benchmarks, avoid stochastic multi-hour public queue drifts, and prevent unauthorized cloud API expenditure.

---

## 2. Scientific Justification for Calibrated Simulation

While physical QPU execution is desirable, open-system calibrated simulation provides distinct scientific and methodological advantages for benchmarking comparative quantum neural network architectures:

1. **Controlled Reproducibility:** Public cloud quantum processors undergo daily re-calibrations, resulting in non-stationary coherence times and fluctuating gate error rates that impede fair, side-by-side benchmarking across multi-seed runs.
2. **Systematic Noise Sweeps:** Calibrated simulation permits continuous scaling of relaxation rates and gate infidelities (from low to severe noise regimes), which is impossible on a fixed physical device.
3. **Statistical Power:** Simulating 27 systematic configurations with 1024 to 4096 measurement shots per evaluation enables statistically significant comparisons without being constrained by cloud quota caps.

---

## 3. Physical Noise Phenomena Captured

The hardware-calibrated simulation framework explicitly models:
- **Thermal Relaxation ($T_1 = 50.0\,\mu\mathrm{s}$):** Spontaneous decay from the excited state $|1\rangle$ to the ground state $|0\rangle$ via Lindblad jump operators $\sqrt{\Gamma_1} \sigma_-$.
- **Pure Dephasing ($T_\phi$, where $1/T_2 = 1/(2T_1) + 1/T_\phi$):** Loss of quantum phase coherence along the $z$-axis via jump operators $\sqrt{\Gamma_\phi/2} \sigma_z$.
- **Finite Pulse Durations:** Single-qubit pulse time $\tau_{\mathrm{1q}} = 35\,\mathrm{ns}$ and cross-resonance pulse time $\tau_{\mathrm{2q}} = 300\,\mathrm{ns}$, directly integrating the physical decay probability $p_{\mathrm{decay}} = 1 - e^{-\tau / T_1}$.
- **Depolarizing Gate Infidelities:** Symmetrized depolarizing channels acting on single-qubit ($p = 0.001$) and two-qubit ($p = 0.010$) operations.
- **State Preparation and Measurement (SPAM) Error:** Classical bit-flip confusion matrix on projective readout ($p_{\mathrm{ro}} = 0.015$).

---

## 4. Unmodeled Hardware Effects and Threats to Validity

The following physical phenomena observed in physical superconducting quantum hardware are not captured in the current simulation suite and represent methodological boundaries:

1. **Spectator Qubit Crosstalk:** Parasitic $ZZ$-coupling and microwave pulse drive spillover between neighboring qubits during simultaneous gate execution.
2. **Two-Level System (TLS) Defect Fluctuations:** Non-Markovian $1/f$ charge and flux noise originating from microscopic defects in the Josephson junction dielectric.
3. **Leakage Outside the Computational Subspace:** Transitions to the $|2\rangle$ and higher non-computational states of the weakly anharmonic transmon oscillator during strong microwave driving.
4. **Spatial Non-Uniformity:** Slight qubit-to-qubit variations across physical transmons on full-scale 127-qubit chips.

---

## 5. Roadmap for Future Physical Hardware Validation

Future extensions of this research will extend the proposed NA-ADR-HQNN architecture to dedicated physical QPU hardware by integrating:
- **Readout Error Mitigation:** M3 (Matrix-free Measurement Mitigation) or TREX (Twirled Readout Error eXtinction) protocols.
- **Gate Error Mitigation:** Zero-Noise Extrapolation (ZNE) via unitary pulse stretching.
- **Dynamical Decoupling:** Periodic $X$-$Y$ CPMG sequences inserted during idle qubit periods to prolong effective coherence during two-qubit gate execution.
