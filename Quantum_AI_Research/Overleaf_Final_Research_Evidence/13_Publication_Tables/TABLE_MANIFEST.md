# Publication Table Manifest & Provenance (Phase 13C)

**Output Directory:** `results_v3_1/tables/` (Packaged in `Overleaf_Final_Research_Evidence/13_Publication_Tables/`)  
**Generator Script:** [scripts/run_phase13c_analysis_tables_and_figures.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/scripts/run_phase13c_analysis_tables_and_figures.py)  
**Formats Provided:** Exact machine-readable `.csv` + booktabs-formatted `.tex` for direct Overleaf `\input{}` inclusion.

| Table ID | Base Filename | Rows | Source Data File / Module | Description |
|---|---|---:|---|---|
| **Table 01** | `tab01_dataset_characteristics.{csv,tex}` | 3 | `src/datasets/dataset_loader.py` | Sample totals (`569`, `200`, `200`), features, qubits, 60/20/20 splits, independence classification. |
| **Table 02** | `tab02_experimental_configurations.{csv,tex}` | 8 | `configs/revised_protocol_v3_1.yaml` | Protocol v3.1 parameters (seeds, noise rates, channels, training hyperparams, hard budgets, penalties). |
| **Table 03** | `tab03_candidate_quantum_architectures.{csv,tex}` | 24 | `CIRCUIT_RESOURCE_VERIFICATION.csv` | Canonical ASAP DAG depth, CNOTs, total gates, circuit + readout params, transpiled depth, feasibility (`v3.1`). |
| **Table 04** | `tab04_classical_baselines.{csv,tex}` | 42 | `results_v3_1/full_classical_baselines_v3_1.csv` | 7 classical baselines (`CompactMLP`, `Tuned_RFF`, etc.) across `Full_Features` and `Reduced_Features` ($n=10$). |
| **Table 05** | `tab05_quantum_baselines.{csv,tex}` | 180 | `results_v3_1/statistics/full_descriptive_stats_v3_1.csv` | 10 quantum baseline policies (`FixedDRQ_L1..L6`, `NonEntanglingDRQ_Best`, `global_best_fixed`, `noise_unaware`, `rule_based`, `budget_constrained_val`, `unconstrained_val_tuned`). |
| **Table 06** | `tab06_proposed_model_results.{csv,tex}` | 72 | `results_v3_1/statistics/full_descriptive_stats_v3_1.csv` | Known-$p$ `objective_adaptive` and Bell-probe `estimated_noise_adaptive` vs. `FixedDRQ_L4` and `budget_constrained_val` ($n=10$). |
| **Table 07** | `tab07_noise_robustness_multichannel.{csv,tex}` | 189 | `results_v3_1/full_noise_channel_robustness_v3_1.csv` | Multi-channel (`amplitude_damping`, `phase_damping`, `bit_flip`) robustness comparing known-$p$ vs. Bell-estimated policies. |
| **Table 08** | `tab08_resource_consumption.{csv,tex}` | 216 | `results_v3_1/full_policy_comparison_v3_1.csv` | Logical depth, CNOT count, total gates, and total trainable parameters across policies and noise rates. |
| **Table 09** | `tab09_ablation_studies.{csv,tex}` | 126 | `results_v3_1/full_ablation_studies_v3_1.csv` | Systematic ablations removing gate ($\lambda_g=0$), depth ($\lambda_d=0$), robustness ($\lambda_r=0$), or budget constraints. |
| **Table 10** | `tab10_statistical_analysis.{csv,tex}` | 144 | `results_v3_1/statistics/full_statistical_analysis_v3_1.csv` | Paired differences, 95% bootstrap CIs, Cohen's $d_z$, rank-biserial $r$, Wilcoxon raw & Holm/BH-FDR adjusted $p$-values. |
| **Table 11** | `tab11_computational_overhead.{csv,tex}` | 36 | `results_v3_1/full_policy_comparison_v3_1.csv` | Decomposed training, search, noisy eval, Bell probe, selection, and selected-circuit inference timings. |
| **Table 12** | `tab12_hardware_inspired_simulation.{csv,tex}` | 3 | `results_v3_1/full_hardware_inspired_v3_1.csv` | Transmon-inspired Aer ideal vs. noisy Macro F1, retention, and density-matrix state fidelity (`114` samples $\times$ `10` seeds). |
