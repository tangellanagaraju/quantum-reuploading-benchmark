# Figure Manifest & Provenance (Phase 13C)

**Output Directory:** `results_v3_1/figures/` (Packaged in `Overleaf_Final_Research_Evidence/12_Publication_Figures/`)  
**Formats Provided:** Vector `PDF`, Vector `SVG`, High-Resolution `PNG` (`300 DPI`)  
**Empirical Data Scope:** **Strictly Train/Validation Splits** (`n=10` seeds; **20% Held-Out Test Split remains LOCKED**).

| Figure ID | File Stem | Category | Source Code / Experimental CSV Inputs | Captions & Scientific Disclaimer |
|---|---|---|---|---|
| **Figure 01** | `fig01_overall_system_architecture` | Conceptual Diagram | `src/datasets/`, `src/adaptive_circuits/`, `src/optimization/` | Overall NA-ADR-HQNN pipeline (leakage-free preprocessing, clean statevector training, mixed-state validation, controller). |
| **Figure 02** | `fig02_quantum_data_reuploading_circuit` | Circuit Schematic | `src/adaptive_circuits/adaptive_qnn.py` L153–171 | Data re-uploading layer ($R_X, R_Y, R_Z$ + entangler) and normalized Pauli-$Z$ ensemble readout. |
| **Figure 03** | `fig03_entanglement_topology_comparison` | Topology Schematic | `src/optimization/resource_optimizer.py`, `circuit_converter.py` | 4-qubit `none` (`0` CX, depth `3L`), `linear` (`3` CX/blk, `1+5L`), and `circular` (`4` CX/blk, `7L`) DAG structures. |
| **Figure 04** | `fig04_architecture_selection_algorithm` | Algorithm Flowchart | `src/optimization/controller.py` | Feasibility filter ($|\mathcal{A}_{\mathrm{feas}}|=11$ on 4q), normalized penalties, and deterministic multi-objective selection. |
| **Figure 05** | `fig05_dataset_distributions` | Exploratory Data | `src/datasets/dataset_loader.py` (`seed=42`, train+val only) | Canonical Breast Cancer PCA-2 projection (`341/114`), Two Moons (`120/40`), Circles (`120/40`); zero test samples. |
| **Figure 06** | `fig06_classical_vs_quantum_comparison` | Empirical (`n=10`) | `results_v3_1/full_classical_baselines_v3_1.csv`, `full_policy_comparison_v3_1.csv` | Validation Macro F1 (`p=0.0`) across 7 classical comparators (incl. `CompactMLP`, `Tuned_RFF`) and quantum models. |
| **Figure 07** | `fig07_macro_f1_vs_noise` | Empirical (`n=10`) | `results_v3_1/full_policy_comparison_v3_1.csv` | Depolarizing noise trajectories (`p in [0.0, 0.05]`) showing Mean ± SD Macro F1 across 8 quantum policies. |
| **Figure 08** | `fig08_balanced_accuracy_vs_noise` | Empirical (`n=10`) | `results_v3_1/full_policy_comparison_v3_1.csv` | Validation Balanced Accuracy trajectories (`Mean ± SD`) across depolarizing noise rates. |
| **Figure 09** | `fig09_selected_depth_vs_noise` | Empirical (`n=10`) | `results_v3_1/full_policy_comparison_v3_1.csv` | Canonical ASAP DAG logical depth selected per policy vs. physical depolarizing noise probability. |
| **Figure 10** | `fig10_cnot_count_comparison` | Empirical (`n=10`) | `results_v3_1/full_policy_comparison_v3_1.csv` | Two-qubit CNOT gate counts across selection policies and noise probabilities. |
| **Figure 11** | `fig11_pareto_frontier` | Empirical (`n=10`) | `full_candidate_results_v3_1.csv`, `full_policy_comparison_v3_1.csv` | Performance–resource trade-off across all 12 candidates at `p=0.050` highlighting dataset-dependent entanglement effects. |
| **Figure 12** | `fig12_ablation_study_results` | Empirical (`n=10`) | `full_ablation_studies_v3_1.csv`, `full_noise_channel_robustness_v3_1.csv` | Penalty weight ablations (`p=0.050`) and multi-channel (`amplitude_damping`, `phase_damping`, `bit_flip`) known- vs. Bell-estimated comparison. |
| **Figure 13** | `fig13_paired_differences_forest_plot` | Statistical (`n=10`) | `results_v3_1/statistics/full_statistical_analysis_v3_1.csv` | Paired $\Delta\mathrm{Macro\,F1}$ (`objective_adaptive - FixedDRQ_L4`) 95% bootstrap CIs alongside CNOT % savings. |
| **Figure 14** | `fig14_hardware_inspired_simulation` | Aer Sim (`n=10`) | `results_v3_1/full_hardware_inspired_v3_1.csv` | Full-validation Qiskit Aer evaluation (`114` BC samples, `1024` shots) under assumed transmon parameters (**NOT physical QPU**). |
| **Figure 15** | `fig15_computational_overhead_analysis` | Overhead (`n=10`) | `results_v3_1/tables/tab11_computational_overhead.csv` | Offline candidate library training + search cost separated cleanly from selected deployment inference time. |
