# Figure Manifest & Provenance (`FIGURE_MANIFEST.md`)

**Final Stage E Figures Directory:** `results_stage_e/figures/` (Packaged in `FINAL_PUBLICATION_EVIDENCE/15_Publication_Figures/`)  
**Validation Figures Archive:** `results_v3_2/figures/` and `results_v3_1/figures/`  
**Generator Script:** [scripts/run_stage_e_analysis_and_figures.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/scripts/run_stage_e_analysis_and_figures.py)  
**Formats Provided:** Vector `PDF`, Vector `SVG`, High-Resolution `PNG` (`300 DPI`)

| Figure ID | File Stem | Category | Source Data / Inputs | Scope & Notes |
|---|---|---|---|---|
| **Figure 01** | `fig01_overall_system_architecture` | Conceptual Diagram | `src/`, `PROTOCOL_V3_2.md` | Complete NA-ADR-HQNN validation-freeze to one-time Stage E held-out pipeline. |
| **Figure 02** | `fig02_quantum_data_reuploading_circuit` | Circuit Schematic | `src/adaptive_circuits/adaptive_qnn.py` | Data re-uploading $R_X, R_Y, R_Z$ + CNOT entanglers + normalized Pauli-$Z$ ensemble readout. |
| **Figure 03** | `fig03_entanglement_topology_comparison` | Topology Schematic | `src/optimization/resource_optimizer.py` | 4-qubit `none` (`3L`), `linear` (`1+5L`), and `circular` (`7L`) ASAP DAG structures. |
| **Figure 04** | `fig04_architecture_selection_algorithm` | Algorithm Flowchart | `src/optimization/controller.py` | Feasibility filter ($D \le 35$) & scalar objective $J(a;\rho_p)$ with cleaned v3.2 comparators. |
| **Figure 05** | `fig05_dataset_distributions` | Data Partitions | `src/datasets/`, `banknote_v3_2.py` | All 4 benchmarks (`Banknote`, `Moons`, `Circles`, `Breast Cancer`), Train+Val vs Held-Out Test (`seed=42`). |
| **Figure 06** | `fig06_final_classical_vs_quantum` | Empirical Test (`n=10`) | `FINAL_CLASSICAL_BASELINE_RESULTS.csv`, `stage_e_policy_test_results.csv` | Held-Out Test Macro F1 (`p=0.0`) across 7 fold-local classical Pipelines & DRQ models. |
| **Figure 07** | `fig07_final_macro_f1_vs_noise` | Empirical Test (`n=10`) | `stage_e_policy_test_results.csv` | Held-Out Test Macro F1 vs Depolarizing `p in [0.0, 0.05]` across all 4 benchmarks. |
| **Figure 08** | `fig08_final_balanced_accuracy_vs_noise` | Empirical Test (`n=10`) | `stage_e_policy_test_results.csv` | Held-Out Test Balanced Accuracy trajectories across all 4 benchmarks. |
| **Figure 09** | `fig09_final_selected_depth_vs_noise` | Empirical Resources | `stage_e_policy_test_results.csv` | Canonical ASAP DAG depth vs noise across frozen validation policies. |
| **Figure 10** | `fig10_final_cnot_count_comparison` | Empirical Resources | `stage_e_policy_test_results.csv` | Two-qubit CNOT counts vs noise across frozen validation policies. |
| **Figure 11** | `fig11_final_pareto_frontier` | Pareto Frontier | `stage_e_candidate_test_results.csv`, `stage_e_policy_test_results.csv` | Held-Out Test Macro F1 vs CNOT gates across all 12 candidates & policies (`p=0.050`). |
| **Figure 12** | `fig12_final_ablation_and_multichannel` | Ablations & Channels | `stage_e_ablation_test_results.csv`, `stage_e_noise_channels_test_results.csv` | Held-Out Test penalty ablations & multi-channel (`AD`, `PD`, `BF`) known vs Bell probe at `p=0.050`. |
| **Figure 13** | `fig13_final_paired_differences_forest` | Statistical (`n=10`) | `stage_e_statistical_analysis.csv` | Held-Out Test paired $\Delta\mathrm{Macro\,F1}$ (`objective_adaptive - FixedDRQ_L4`) 95% CIs & CNOT % savings. |
| **Figure 14** | `fig14_final_hardware_inspired_simulation` | Aer Sim (`n=10`) | `stage_e_hardware_inspired_test.csv` | Held-Out Test Qiskit Aer evaluation (`Banknote` `270`, `BC` `114`) under assumed transmon params (NOT live QPU). |
| **Figure 15** | `fig15_final_computational_overhead` | Overhead (`n=10`) | `tab11_final_computational_overhead.csv` | Clean active-CPU offline search medians (standby isolated) vs Held-Out Test deployment latency. |
| **Figure 16** | `fig16_final_confusion_matrices` | Confusion Matrices | `stage_e_policy_test_results.csv` | Summed 10-seed Held-Out Test confusion matrices (`p=0.050`) across all 4 benchmarks & 3 quantum policies. |
