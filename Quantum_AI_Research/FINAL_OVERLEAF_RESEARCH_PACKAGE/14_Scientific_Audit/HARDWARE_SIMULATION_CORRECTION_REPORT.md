# Hardware-Inspired Simulation & Noise Probe Correction Report (Phase 13A)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-01  
**Status:** **VERIFIED** (Hardware-inspired Qiskit Aer simulation + Bell probe identifiability verified on saved pilot checkpoints; live physical IBM Quantum execution remains **BLOCKED / OPTIONAL**)

---

## 1. Pre-Correction Defects Diagnosed

1. **Untrained Random Weights + Hardcoded Baseline (`CORR-06`):**
   - `scripts/run_hardware_validation.py` (L169–170) hardcoded `"ideal_f1_baseline": 0.915, "ideal_f1_proposed": 0.915` while simulating **untrained random weights**, generating contradictory low noisy F1 (`0.2038` mean fixed vs `0.3726` mean adaptive in `results/tables/simulator_hardware_comparison.csv`) that conflicted with pre-correction manuscript claims (`0.921` and `0.742`).
2. **Misleading "Hardware-Calibrated" Labeling:**
   - Pre-correction text described synthetic Qiskit Aer parameters as "hardware-calibrated" without live backend calibration snapshots or timestamps.
3. **Unverified Bell-State Noise Estimator (`CORR-07`):**
   - `estimate_noise_level` returned a fixed scalar multiplier without executing any quantum Bell-state circuit.

---

## 2. Implemented Corrections

1. **Checkpoint Persistence & Exact Sign Parity (`src/adaptive_circuits/adaptive_qnn.py`, `src/hardware_validation/hardware_simulator.py`):**
   - Saved trained PennyLane parameters (`weights`, `meas_weights`, `bias`, `logit_scale`) to `.npz`/`.json` checkpoints (`96` files = `48` model pairs in `results_v2/pilot/checkpoints/`).
   - Fixed Qiskit Aer expectation-to-logit mapping with `positive_on_nonnegative_z=True`, weighted measurement vector `meas_weights`, and learned `bias`. Verified PennyLane vs Qiskit parity in `tests/test_training_gradients.py::test_bell_probe_and_hardware_checkpoint_alignment`.
2. **Real Density-Matrix State Fidelity (`compute_circuit_state_fidelity`):**
   - Removed proxy heuristics; computed exact noiseless vs noisy density-matrix fidelity $\mathcal{F}(\rho_{\mathrm{ideal}}, \rho_{\mathrm{noisy}})$ over validation inputs on `AerSimulator(method="density_matrix")`.
3. **Explicit Hardware-Inspired Terminology (`configs/revised_protocol_v3.yaml`):**
   - Explicitly labeled parameters: *"Assumed representative superconducting transmon parameters (NOT timestamped calibration)"* (`basis_gates=["rz","sx","x","cx","id"]`, linear coupling map `[[0,1],[1,0],[1,2],[2,1],[2,3],[3,2]]`, $T_1=50\,\mu\text{s}, T_2=70\,\mu\text{s}$, $t_{1q}=35\,\text{ns}, t_{2q}=300\,\text{ns}$, $p_1=0.0005, p_{\mathrm{cx}}=0.010, p_{\mathrm{ro}}=0.015$).
4. **Real 2-Qubit Bell-State Parity Probe (`run_bell_state_noise_probe` in `src/adaptive_circuits/noise_aware_drq.py`):**
   - Executed across 4 channels $\times$ 6 noise levels $\times$ `{0 (exact), 1024}` shots (`results_v2/pilot/pilot_bell_probe_results.csv`).

---

## 3. Verified Empirical Evidence

### 3.1 Matched Checkpoint Hardware-Inspired Aer Evaluation (`results_v2/pilot/pilot_hardware_inspired_results.csv`)
Evaluated on `40` Breast Cancer validation samples at `1024` shots per model/seed:

| Seed | Model Label | Arch ID | Transpiled Depth | Transpiled CX | Ideal Aer F1 | HW-Inspired F1 | Retention | Mean State Fidelity |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 42 | `FixedDRQ_L4` | `L4_linear` | 41 | 12 | 0.9655 | 0.9655 | 1.000 | **0.8084** |
| 42 | `FixedDRQ_L2` | `L2_linear` | 25 | 6 | 0.9655 | 0.9655 | 1.000 | **0.9068** |
| 42 | `ObjectiveAdaptive_L2_none` | `L2_none` | **6** | **0** | 0.9333 | 0.9333 | 1.000 | **0.9914** |
| 123 | `FixedDRQ_L4` | `L4_linear` | 41 | 12 | 0.8965 | 0.8965 | 1.000 | **0.7994** |
| 123 | `FixedDRQ_L2` | `L2_linear` | 25 | 6 | 0.9333 | 0.9333 | 1.000 | **0.9016** |
| 123 | `ObjectiveAdaptive_L2_none` | `L2_none` | **6** | **0** | 0.9333 | 0.9333 | 1.000 | **0.9909** |

**Key Finding:** Pruning noisy CNOT gates improves transpiled quantum state fidelity from `0.7994–0.8084` (`FixedDRQ_L4`, depth `41`, `12` CX) to `0.9909–0.9914` (`ObjectiveAdaptive_L2_none`, depth `6`, `0` CX) on representative superconducting parameters, with zero drop between noiseless Aer F1 and hardware-inspired noisy Aer F1 (retention `1.000`). *(Note: seed 123 `ObjectiveAdaptive_L2_none` `0.9333` outperformed `FixedDRQ_L4` `0.8965` on the 40-sample validation subset, whereas on seed 42 `FixedDRQ_L4` scored `0.9655` vs `0.9333`.)*

### 3.2 Bell-State Noise Probe Identifiability (`results_v2/pilot/pilot_bell_probe_results.csv`)
At exact simulation (`shots=0`, `true_p=0.050`):
- `depolarizing`: `parity_z0_z1 = 0.813037`, `estimated_p_eff = 0.037822`, `abs_error = 0.012178`
- `amplitude_damping`: `parity_z0_z1 = 0.909750`, `estimated_p_eff = 0.017527`, `abs_error = 0.032473`
- `phase_damping`: `parity_z0_z1 = 1.000000`, `estimated_p_eff = 0.000000`, `abs_error = 0.050000` (**100% blind to pure dephasing**)
- `bit_flip`: `parity_z0_z1 = 0.729000`, `estimated_p_eff = 0.056984`, `abs_error = 0.006984`
- All 48 rows set `channel_identifiable = False`: single-basis $ZZ$ parity cannot identify the physical error channel type.

---

## 4. Remaining Limitations

- Live IBM Quantum backend execution was **not** performed due to absence of active hardware credentials and API tokens (**BLOCKED / OPTIONAL**). All Aer runs must strictly be cited as **hardware-inspired open-system density-matrix simulation**.
