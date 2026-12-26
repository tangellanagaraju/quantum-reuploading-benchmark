# Publication Table Manifest & Provenance (`TABLE_MANIFEST.md`)

**Final Stage E Tables Directory:** `results_stage_e/tables/` (Packaged in `FINAL_PUBLICATION_EVIDENCE/16_Publication_Tables/`)  
**Validation Tables Archive:** `results_v3_2/tables/` and `results_v3_1/tables/`  
**Generator Script:** [scripts/run_stage_e_analysis_and_figures.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/scripts/run_stage_e_analysis_and_figures.py)  
**Formats Provided:** Exact `.csv` + booktabs `.tex` for direct Overleaf `\input{}` inclusion.

| Table ID | Base Filename | Source Data / Module | Description |
|---|---|---|---|
| **Table 01** | `tab01_final_dataset_characteristics.{csv,tex}` | `src/datasets/`, `banknote_v3_2.py` | Sample totals, qubits, 60/20/20 splits, statistical regimes, historical disclosures across 4 benchmarks. |
| **Table 02** | `tab02_final_experimental_configurations.{csv,tex}` | `configs/protocol_v3_2.yaml` | Seeds, depth/entanglement grid, hard budget, frozen penalties, noise channels, Aer params. |
| **Table 03** | `tab03_final_candidate_quantum_architectures.{csv,tex}` | `CIRCUIT_RESOURCE_VERIFICATION.csv`, `v3_2_resource_verification.csv` | Canonical ASAP DAG depth, CNOTs, total gates, params, feasibility across 2q & 4q grids. |
| **Table 04** | `tab04_final_classical_baselines.{csv,tex}` | `FINAL_CLASSICAL_BASELINE_RESULTS.csv` | Held-Out Test metrics (`350` Stage A Pipeline evaluations across all 4 datasets, `n=10`). |
| **Table 05** | `tab05_final_quantum_baselines.{csv,tex}` | `stage_e_descriptive_stats.csv` | Held-Out Test Macro F1, Balanced Acc, MCC, AUC, Loss, CNOT/depth for 8 quantum baselines. |
| **Table 06** | `tab06_final_adaptive_and_secondary_models.{csv,tex}` | `stage_e_descriptive_stats.csv` | Primary `objective_adaptive` vs `FixedDRQ_L4`, `rule_based`, and secondary unconstrained policies. |
| **Table 07** | `tab07_final_noise_channels_test.{csv,tex}` | `stage_e_noise_channels_test_results.csv` | Multi-channel (`amplitude_damping`, `phase_damping`, `bit_flip`) test performance & Bell-probe `estimated_rule_based`. |
| **Table 08** | `tab08_final_resource_analysis.{csv,tex}` | `FINAL_RESOURCE_ANALYSIS.csv` | Mean circuit depth, CNOT count, total gates, params, and test inference times. |
| **Table 09** | `tab09_final_ablation_studies_test.{csv,tex}` | `stage_e_ablation_test_results.csv` | Held-Out Test ablations across 7 controller variants (`p in [0.0, 0.05]`). |
| **Table 10** | `tab10_final_statistical_analysis.{csv,tex}` | `stage_e_statistical_analysis.csv` | Paired test effects vs `FixedDRQ_L4`, 95% CIs, Cohen's $d_z$, Wilcoxon & Nadeau–Bengio Holm $p$-values. |
| **Table 10b** | `tab10b_final_oa_vs_rule_based.{csv,tex}` | `stage_e_stat_vs_rule_based.csv` | Paired held-out test comparison `objective_adaptive` vs heuristic `rule_based`. |
| **Table 11** | `tab11_final_computational_overhead.{csv,tex}` | `tab11_v3_2_all_datasets_overhead.csv`, `stage_e_policy_test_results.csv` | Clean offline training medians (standby isolated) alongside Stage E held-out test inference medians. |
| **Table 12** | `tab12_final_hardware_inspired_test.{csv,tex}` | `stage_e_hardware_inspired_test.csv` | Stage E Held-Out Test Qiskit Aer evaluation (`Banknote` + `BC`, assumed transmon params; NOT live QPU). |
| **Table 13** | `tab13_val_vs_heldout_generalization.{csv,tex}` | `stage_e_val_vs_test_comparison.csv` | Side-by-side Protocol `v3.2` validation vs Stage E held-out test Macro F1 & CNOT counts. |
