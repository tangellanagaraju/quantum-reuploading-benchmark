# Verified Figure Captions (Phase 13A v2 Package)

All figures are provided in vector (`PDF`, `SVG`) and 300-DPI raster (`PNG`) formats for direct Overleaf insertion. Legacy v1 result plots from `results/figures/publication/` (figs 04-20) are intentionally **excluded** because they plotted pre-correction collapsed/hardcoded numbers.

## Conceptual & Architectural Diagrams (`architecture_diagrams/`)
- **Fig. A1 (`fig01_system_architecture`):** End-to-end architecture of NA-ADR-HQNN integrating zero-leakage preprocessing, data re-uploading quantum circuits, Bell-state noise estimation, and multi-objective architecture selection.
- **Fig. A2 (`fig02_controller_flowchart`):** Decision workflow of `NoiseAwareController` filtering 12 candidate architectures against `ResourceBudget` feasibility constraints before minimizing validation loss + gate/depth/robustness penalties.
- **Fig. A3 (`fig03_quantum_circuit_schematic`):** Parameterized single-qubit data re-uploading layer structure ($R_X, R_Y, R_Z$ with alternating encoding/variational blocks) and entangling topology variants (`none`, `linear`, `circular`).

## Verified Experimental Figures (`v2_pilot/`)
- **Fig. V1 (`v2_pilot_fig01_classical_vs_quantum`):** Comparison of revalidated quantum DRQ policies against `DummyMajority` and tuned classical baselines (`LogisticRegression`, `ParameterMatchedNN`, `RandomForest`, `SVM_RBF`, `StandardMLP`) on pilot `breast_cancer` and `moons` validation splits (`n=2` seeds).
- **Fig. V2 (`v2_pilot_fig02_policy_noise_resilience`):** Validation Macro F1 trajectories across depolarizing noise rates `p in {0.000, 0.005, 0.020, 0.050}` comparing `objective_adaptive`, `rule_based`, `noise_unaware`, `resource_unaware`, `per_noise_val_tuned`, and `FixedDRQ_L4`.
- **Fig. V3 (`v2_pilot_fig03_cnot_pareto_tradeoff`):** Two-qubit CNOT count versus validation Macro F1 Pareto frontier across all 12 trained candidate architectures, highlighting dataset-dependent entanglement sensitivity (`breast_cancer` vs. `moons`).
- **Fig. V4 (`v2_pilot_fig04_bell_probe_identifiability`):** Bell-state $ZZ$ parity probe response (`exact` vs. `1024` shots) showing systematic underestimation under `amplitude_damping` and complete blindness to pure `phase_damping`.
- **Fig. V5 (`v2_pilot_fig05_hardware_inspired_checkpoints`):** Saved-checkpoint Aer evaluation comparing noiseless vs. transmon-inspired noisy Macro F1 and exact density-matrix state fidelity across `FixedDRQ_L4`, `FixedDRQ_L2`, and `ObjectiveAdaptive_L2_none`.
