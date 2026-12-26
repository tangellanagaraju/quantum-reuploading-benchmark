# Project Summary — NA-ADR-HQNN Research (Phase 13C)

**Title:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Completion Checkpoint:** Phase 13C (Validation Sweep & Verified Evidence Preparation Complete; Held-Out Test Split Locked)  
**Active Protocol Version:** `3.1-phase13c` ([configs/revised_protocol_v3_1.yaml](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/configs/revised_protocol_v3_1.yaml))

---

## 1. Core Research Architecture & Scope

This project rigorously investigates whether resource-aware, post-training discrete architecture selection over parameterized data re-uploading quantum neural networks (`NA-ADR-HQNN`) can reduce two-qubit CNOT counts and circuit depth under depolarizing, amplitude-damping, phase-damping, and bit-flip noise channels without ungrounded claims of universal quantum advantage or end-to-end noise-aware gradient training.

- **Clean Training + Validation Selection Paradigm:** All 12 candidate architectures ($L \in \{1, 2, 4, 6\} \times \{\text{none}, \text{linear}, \text{circular}\}$) are trained under noiseless statevector `backprop` (`default.qubit`) using `pennylane.numpy` `AdamOptimizer` (`logaddexp` binary cross-entropy aligned with $P(y=1\mid x)=\sigma(\kappa(\bar{e}(x)+b))$). Checkpoints are then evaluated under simulated Kraus channels (`default.mixed`), and `NoiseAwareController` selects architectures subject to hard canonical ASAP DAG feasibility budgets (`max_qubits=4, max_depth=35, max_cnot=24, max_total=100, max_params=80`).
- **Scope Honesty:**
  1. The Bell-state parity probe (`run_bell_state_noise_probe`) is explicitly benchmarked against known-$p$ selection (`objective_adaptive` vs. `estimated_noise_adaptive`), proving channel non-identifiability under pure phase damping.
  2. Classical superiority/parity boundaries (`H_2`) are established against seven tuned/structured classical comparators (`DummyMajority`, `LogisticRegression`, `CompactMLP`, `RandomForest`, `SVM_RBF`, train-CV `Tuned_RFF`, and `StandardMLP`).
  3. Transmon-inspired Qiskit Aer simulations across 10 Breast Cancer validation splits quantify open-system state fidelity gains under assumed physical parameters (`T1=50us, T2=70us, p_cx=0.010`), explicitly separated from live physical QPU execution.

---

## 2. Software Verification & Remediation Trajectory (Phases 13A -> 13C)

| Phase | Milestone Verified | Key Artifact |
|---|---|---|
| **13A** | Snapshot backup `backups/pre_correction_v1/`, restored PennyLane autodiff (`dev.name`, removed `float()` casts), unified BCE loss/sign, proved legacy v1 stats/HW contradictions, 2-seed pilot recovery. | [CRITICAL_ISSUES_RESOLUTION_REPORT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/CRITICAL_ISSUES_RESOLUTION_REPORT.md) |
| **13B** | Canonical ASAP DAG resource accounting (`v2.0-canonical-dag`), fixed `create_qiskit_drq_circuit` circular CNOTs, enforced `max_qubits`, eliminated redundant policies (`budget_constrained_val` vs `unconstrained_val_tuned` + `global_best_fixed`), renamed `CompactMLP`, added `Tuned_RFF`, built SHA-256 manifest, verified `270/270` tests. | [PHASE_13B_CORRECTION_REPORT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/PHASE_13B_CORRECTION_REPORT.md) |
| **13C** | Executed complete 10-seed, 3-dataset Protocol v3.1 sweep (`7,992` empirical records across depolarizing & 3 extra noise channels, penalty ablations, and 10-seed Aer simulations), generated 15 figures (`PDF`/`SVG`/`PNG`), 12 CSV+LaTeX tables, claim-evidence matrix, and `Overleaf_Final_Research_Evidence.zip`. | [PHASE_13C_COMPLETION_REPORT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/PHASE_13C_COMPLETION_REPORT.md) |
