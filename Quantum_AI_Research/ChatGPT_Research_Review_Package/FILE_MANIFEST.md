# File Manifest — ChatGPT Research Review Package

**Package Directory:** `C:\Users\Dell\OneDrive\Desktop\Quantum_AI_Research\ChatGPT_Research_Review_Package`
**Total Included Files:** 528
**Total Original Size (Included Files):** 16.12 MB
**Total Compressed ZIP Size (All 5 Archives):** 11.84 MB

## 1. ZIP Package Summary

| Archive | File Count | Original Size | Final ZIP Size | Under 30 MB Target |
|---|---:|---:|---:|:---:|
| `01_Research_Manuscript.zip` | 106 | 3.61 MB | 2.93 MB | Yes |
| `02_Experimental_Results.zip` | 204 | 10.63 MB | 7.92 MB | Yes |
| `03_Source_Code_and_Configurations.zip` | 151 | 1.00 MB | 333.53 KB | Yes |
| `04_Research_Audit_and_Reports.zip` | 34 | 229.50 KB | 94.46 KB | Yes |
| `05_Journal_Submission_Package.zip` | 33 | 658.90 KB | 582.57 KB | Yes |

## 2. Excluded Files & Directories

| Path / Pattern | Exclusion Reason |
|---|---|
| `.venv/` | Excluded Python virtual environment and installed third-party packages (~500 MB) |
| `.git/` | Excluded Git object database and commit history |
| `__pycache__/ & *.pyc` | Excluded Python bytecode caches |
| `.pytest_cache/ & .ruff_cache/ & results/.matplotlib/` | Excluded tool/cache temporary files |
| `results/checkpoints/` | Excluded checkpoint placeholder directory |
| `results/logs/` | Excluded raw runtime execution logs |
| `data/` | Excluded raw/processed binary dataset copies (sonar.csv, .npy splits) per instructions |
| `notebooks/` | Excluded Jupyter notebook files to prevent redundancy (all code and outputs captured in src/, scripts/, results/, and manuscript/) |
| `research_paper/manuscript/, latex/, reviews/, supplementary/, submission_documents/, publication_package/` | Excluded superseded drafts and nested ZIP duplicates in favor of final_* and journal_submission/ |
| `research_paper/main.tex, references.bib, abstract.md, conclusion.md, introduction.md, methodology.md, related_work.md` | Excluded superseded skeleton drafts replaced by research_paper/final_latex/ and NA_ADR_HQNN_Final_Manuscript.* |
| `research_paper/journal_submission/16_Research_Code.zip & 17_LaTeX_Source.zip` | Excluded nested ZIPs already provided uncompressed in Packages 01 and 03 |
| `literature_review/references.bib` | Excluded duplicate BibTeX file (canonical 45-entry BibTeX in Package 01 and Package 05) |
| `results/figures/nb*, root fig_*, phase*.svg` | Excluded notebook intermediate plots and duplicate SVG files for earlier phase figures (all 26 final publication + hardware figures preserved at full 300 DPI PNG, PDF, and SVG) |
| `*.gitkeep` | Excluded empty repository placeholder files |

## 3. Missing Expected Files Check

All required deliverables requested for scientific review and journal submission verification were located and packaged. **Missing files count: 0.**

## 4. Complete Included File Inventory

### 01_Research_Manuscript.zip (106 files, Orig: 3.61 MB, ZIP: 2.93 MB)

| Archive Path | Original Size |
|---|---:|
| `README.md` | 2.53 KB |
| `research_paper/final_manuscript/NA_ADR_HQNN_Final_Manuscript.docx` | 43.12 KB |
| `research_paper/final_manuscript/NA_ADR_HQNN_Final_Manuscript.md` | 21.08 KB |
| `research_paper/final_manuscript/NA_ADR_HQNN_Final_Manuscript.pdf` | 20.10 KB |
| `research_paper/final_latex/figures/fig01_system_architecture.pdf` | 16.89 KB |
| `research_paper/final_latex/figures/fig01_system_architecture.png` | 80.45 KB |
| `research_paper/final_latex/figures/fig02_controller_flowchart.pdf` | 24.14 KB |
| `research_paper/final_latex/figures/fig02_controller_flowchart.png` | 92.54 KB |
| `research_paper/final_latex/figures/fig03_quantum_circuit_schematic.pdf` | 17.67 KB |
| `research_paper/final_latex/figures/fig03_quantum_circuit_schematic.png` | 85.12 KB |
| `research_paper/final_latex/figures/fig04_classical_vs_quantum.pdf` | 27.04 KB |
| `research_paper/final_latex/figures/fig04_classical_vs_quantum.png` | 99.73 KB |
| `research_paper/final_latex/figures/fig05_proposed_vs_fixed_baselines.pdf` | 24.38 KB |
| `research_paper/final_latex/figures/fig05_proposed_vs_fixed_baselines.png` | 75.93 KB |
| `research_paper/final_latex/figures/fig06_macro_f1_vs_quantum_noise.pdf` | 28.25 KB |
| `research_paper/final_latex/figures/fig06_macro_f1_vs_quantum_noise.png` | 123.58 KB |
| `research_paper/final_latex/figures/fig07_depth_vs_noise.pdf` | 26.57 KB |
| `research_paper/final_latex/figures/fig07_depth_vs_noise.png` | 80.80 KB |
| `research_paper/final_latex/figures/fig08_cnot_gate_savings.pdf` | 26.85 KB |
| `research_paper/final_latex/figures/fig08_cnot_gate_savings.png` | 80.72 KB |
| `research_paper/final_latex/figures/fig09_circuit_depth_scaling.pdf` | 27.37 KB |
| `research_paper/final_latex/figures/fig09_circuit_depth_scaling.png` | 121.79 KB |
| `research_paper/final_latex/figures/fig10_ablation_breakdown.pdf` | 34.06 KB |
| `research_paper/final_latex/figures/fig10_ablation_breakdown.png` | 155.22 KB |
| `research_paper/final_latex/figures/fig11_pareto_frontiers.pdf` | 32.00 KB |
| `research_paper/final_latex/figures/fig11_pareto_frontiers.png` | 115.86 KB |
| `research_paper/final_latex/figures/fig12_noise_robustness_radar.pdf` | 31.40 KB |
| `research_paper/final_latex/figures/fig12_noise_robustness_radar.png` | 276.40 KB |
| `research_paper/final_latex/figures/fig13_shot_convergence.pdf` | 28.26 KB |
| `research_paper/final_latex/figures/fig13_shot_convergence.png` | 108.84 KB |
| `research_paper/final_latex/figures/fig14_computational_scalability.pdf` | 27.61 KB |
| `research_paper/final_latex/figures/fig14_computational_scalability.png` | 127.89 KB |
| `research_paper/final_latex/figures/fig15_training_convergence.pdf` | 30.72 KB |
| `research_paper/final_latex/figures/fig15_training_convergence.png` | 141.48 KB |
| `research_paper/final_latex/figures/fig16_forest_plot_differences.pdf` | 26.62 KB |
| `research_paper/final_latex/figures/fig16_forest_plot_differences.png` | 75.58 KB |
| `research_paper/final_latex/figures/fig17_effect_size_comparison.pdf` | 31.33 KB |
| `research_paper/final_latex/figures/fig17_effect_size_comparison.png` | 94.41 KB |
| `research_paper/final_latex/figures/fig18_statistical_heatmap.pdf` | 23.36 KB |
| `research_paper/final_latex/figures/fig18_statistical_heatmap.png` | 91.40 KB |
| `research_paper/final_latex/figures/fig19_computational_resources.pdf` | 24.22 KB |
| `research_paper/final_latex/figures/fig19_computational_resources.png` | 73.81 KB |
| `research_paper/final_latex/figures/fig20_noise_uncertainty.pdf` | 23.56 KB |
| `research_paper/final_latex/figures/fig20_noise_uncertainty.png` | 79.29 KB |
| `research_paper/final_latex/figures/hw_fig01_processor_connectivity.pdf` | 12.67 KB |
| `research_paper/final_latex/figures/hw_fig01_processor_connectivity.png` | 58.25 KB |
| `research_paper/final_latex/figures/hw_fig02_logical_vs_transpiled_gates.pdf` | 25.72 KB |
| `research_paper/final_latex/figures/hw_fig02_logical_vs_transpiled_gates.png` | 89.74 KB |
| `research_paper/final_latex/figures/hw_fig03_circuit_depth_expansion.pdf` | 25.29 KB |
| `research_paper/final_latex/figures/hw_fig03_circuit_depth_expansion.png` | 89.30 KB |
| `research_paper/final_latex/figures/hw_fig04_simulator_vs_calibrated_performance.pdf` | 25.39 KB |
| `research_paper/final_latex/figures/hw_fig04_simulator_vs_calibrated_performance.png` | 81.65 KB |
| `research_paper/final_latex/figures/hw_fig05_shot_noise_variability.pdf` | 26.85 KB |
| `research_paper/final_latex/figures/hw_fig05_shot_noise_variability.png` | 107.72 KB |
| `research_paper/final_latex/figures/hw_fig06_hardware_cnot_savings.pdf` | 26.50 KB |
| `research_paper/final_latex/figures/hw_fig06_hardware_cnot_savings.png` | 93.61 KB |
| `research_paper/final_latex/main.tex` | 14.81 KB |
| `research_paper/final_latex/references.bib` | 21.58 KB |
| `research_paper/final_latex/supplementary.tex` | 1.02 KB |
| `research_paper/final_latex/tables/table01_dataset_characteristics.tex` | 498 B |
| `research_paper/final_latex/tables/table02_experimental_configurations.tex` | 759 B |
| `research_paper/final_latex/tables/table03_classical_ml_results.tex` | 2.40 KB |
| `research_paper/final_latex/tables/table04_quantum_ml_results.tex` | 819 B |
| `research_paper/final_latex/tables/table05_proposed_model_comparison.tex` | 1.20 KB |
| `research_paper/final_latex/tables/table06_noise_robustness_results.tex` | 3.90 KB |
| `research_paper/final_latex/tables/table07_quantum_resource_consumption.tex` | 561 B |
| `research_paper/final_latex/tables/table08_ablation_study_results.tex` | 3.73 KB |
| `research_paper/final_latex/tables/table09_statistical_hypothesis_testing.tex` | 987 B |
| `research_paper/final_latex/tables/table10_effect_sizes_and_confidence_intervals.tex` | 1.28 KB |
| `research_paper/final_latex/tables/table11_scalability_results.tex` | 484 B |
| `research_paper/final_latex/tables/table12_measurement_shot_analysis.tex` | 856 B |
| `research_paper/final_latex/tables/table13_computational_cost_comparison.tex` | 489 B |
| `research_paper/final_latex/tables/table14_research_hypothesis_assessment.tex` | 1.43 KB |
| `research_paper/final_latex/tables/table15_literature_comparison.tex` | 758 B |
| `research_paper/final_latex/README.md` | 846 B |
| `research_paper/final_supplementary/Extended_Experimental_Results.csv` | 4.40 KB |
| `research_paper/final_supplementary/Reproducibility_Guide.md` | 1.05 KB |
| `research_paper/final_supplementary/Supplementary_Materials.pdf` | 1.85 KB |
| `research_paper/mathematical_background.md` | 7.93 KB |
| `research_paper/mathematical_formulation.md` | 9.73 KB |
| `research_paper/proposed_methodology.md` | 7.01 KB |
| `research_paper/proposed_algorithm.md` | 7.48 KB |
| `research_paper/computational_complexity.md` | 4.04 KB |
| `research_paper/experimental_protocol.md` | 6.34 KB |
| `research_paper/experimental_setup.md` | 2.76 KB |
| `research_paper/dataset_description.md` | 3.70 KB |
| `research_paper/classical_baselines.md` | 5.63 KB |
| `research_paper/quantum_baselines.md` | 13.69 KB |
| `research_paper/noise_modeling.md` | 4.12 KB |
| `research_paper/resource_optimization.md` | 3.15 KB |
| `research_paper/robustness_analysis.md` | 2.94 KB |
| `research_paper/ablation_studies.md` | 3.19 KB |
| `research_paper/statistical_methodology.md` | 4.29 KB |
| `research_paper/hardware_validation.md` | 5.51 KB |
| `research_paper/hardware_limitations.md` | 4.60 KB |
| `research_paper/results.md` | 2.83 KB |
| `research_paper/discussion.md` | 3.57 KB |
| `research_paper/threats_to_validity.md` | 2.72 KB |
| `research_paper/limitations.md` | 3.33 KB |
| `research_paper/scientific_contributions.md` | 2.89 KB |
| `research_paper/figure_captions.md` | 4.00 KB |
| `research_paper/table_captions.md` | 2.93 KB |
| `research_paper/paper_draft.md` | 32.66 KB |
| `research_paper/proposal.md` | 16.51 KB |
| `docs/architecture.md` | 5.33 KB |
| `docs/mathematical_notes.md` | 650 B |

### 02_Experimental_Results.zip (204 files, Orig: 10.63 MB, ZIP: 7.92 MB)

| Archive Path | Original Size |
|---|---:|
| `results/tables/ablation_study_results.csv` | 24.17 KB |
| `results/tables/adaptive_pilot_results.csv` | 33.19 KB |
| `results/tables/adjusted_p_values.csv` | 735 B |
| `results/tables/architecture_selection_results.csv` | 3.23 KB |
| `results/tables/budget_feasibility_results.csv` | 666 B |
| `results/tables/circuit_resources.csv` | 1.38 KB |
| `results/tables/classical_baseline_results.csv` | 14.41 KB |
| `results/tables/classical_baselines.csv` | 2.39 KB |
| `results/tables/classical_quantum_comparison.csv` | 2.86 KB |
| `results/tables/confidence_interval_results.csv` | 862 B |
| `results/tables/dataset_summary.csv` | 2.22 KB |
| `results/tables/descriptive_statistics.csv` | 44.58 KB |
| `results/tables/effect_size_results.csv` | 767 B |
| `results/tables/entanglement_noise_results.csv` | 3.26 KB |
| `results/tables/final_adaptive_results.csv` | 9.19 KB |
| `results/tables/final_classical_results.csv` | 20.96 KB |
| `results/tables/final_model_comparison.csv` | 4.40 KB |
| `results/tables/final_publication_tables/table01_dataset_characteristics.csv` | 288 B |
| `results/tables/final_publication_tables/table01_dataset_characteristics.md` | 480 B |
| `results/tables/final_publication_tables/table01_dataset_characteristics.tex` | 498 B |
| `results/tables/final_publication_tables/table02_experimental_configurations.csv` | 591 B |
| `results/tables/final_publication_tables/table02_experimental_configurations.md` | 715 B |
| `results/tables/final_publication_tables/table02_experimental_configurations.tex` | 759 B |
| `results/tables/final_publication_tables/table03_classical_ml_results.csv` | 2.79 KB |
| `results/tables/final_publication_tables/table03_classical_ml_results.md` | 3.29 KB |
| `results/tables/final_publication_tables/table03_classical_ml_results.tex` | 2.40 KB |
| `results/tables/final_publication_tables/table04_quantum_ml_results.csv` | 559 B |
| `results/tables/final_publication_tables/table04_quantum_ml_results.md` | 802 B |
| `results/tables/final_publication_tables/table04_quantum_ml_results.tex` | 819 B |
| `results/tables/final_publication_tables/table05_proposed_model_comparison.csv` | 944 B |
| `results/tables/final_publication_tables/table05_proposed_model_comparison.md` | 1.25 KB |
| `results/tables/final_publication_tables/table05_proposed_model_comparison.tex` | 1.20 KB |
| `results/tables/final_publication_tables/table06_noise_robustness_results.csv` | 3.51 KB |
| `results/tables/final_publication_tables/table06_noise_robustness_results.md` | 4.32 KB |
| `results/tables/final_publication_tables/table06_noise_robustness_results.tex` | 3.90 KB |
| `results/tables/final_publication_tables/table07_quantum_resource_consumption.csv` | 324 B |
| `results/tables/final_publication_tables/table07_quantum_resource_consumption.md` | 537 B |
| `results/tables/final_publication_tables/table07_quantum_resource_consumption.tex` | 561 B |
| `results/tables/final_publication_tables/table08_ablation_study_results.csv` | 2.89 KB |
| `results/tables/final_publication_tables/table08_ablation_study_results.md` | 3.57 KB |
| `results/tables/final_publication_tables/table08_ablation_study_results.tex` | 3.73 KB |
| `results/tables/final_publication_tables/table09_statistical_hypothesis_testing.csv` | 949 B |
| `results/tables/final_publication_tables/table09_statistical_hypothesis_testing.md` | 1.19 KB |
| `results/tables/final_publication_tables/table09_statistical_hypothesis_testing.tex` | 987 B |
| `results/tables/final_publication_tables/table10_effect_sizes_and_confidence_intervals.csv` | 1.09 KB |
| `results/tables/final_publication_tables/table10_effect_sizes_and_confidence_intervals.md` | 1.42 KB |
| `results/tables/final_publication_tables/table10_effect_sizes_and_confidence_intervals.tex` | 1.28 KB |
| `results/tables/final_publication_tables/table11_scalability_results.csv` | 346 B |
| `results/tables/final_publication_tables/table11_scalability_results.md` | 632 B |
| `results/tables/final_publication_tables/table11_scalability_results.tex` | 484 B |
| `results/tables/final_publication_tables/table12_measurement_shot_analysis.csv` | 827 B |
| `results/tables/final_publication_tables/table12_measurement_shot_analysis.md` | 1.06 KB |
| `results/tables/final_publication_tables/table12_measurement_shot_analysis.tex` | 856 B |
| `results/tables/final_publication_tables/table13_computational_cost_comparison.csv` | 256 B |
| `results/tables/final_publication_tables/table13_computational_cost_comparison.md` | 406 B |
| `results/tables/final_publication_tables/table13_computational_cost_comparison.tex` | 489 B |
| `results/tables/final_publication_tables/table14_research_hypothesis_assessment.csv` | 1.22 KB |
| `results/tables/final_publication_tables/table14_research_hypothesis_assessment.md` | 1.45 KB |
| `results/tables/final_publication_tables/table14_research_hypothesis_assessment.tex` | 1.43 KB |
| `results/tables/final_publication_tables/table15_literature_comparison.csv` | 536 B |
| `results/tables/final_publication_tables/table15_literature_comparison.md` | 732 B |
| `results/tables/final_publication_tables/table15_literature_comparison.tex` | 758 B |
| `results/tables/final_quantum_results.csv` | 30.77 KB |
| `results/tables/gradient_trainability_results.csv` | 1.41 KB |
| `results/tables/hardware_validation_results.csv` | 3.25 KB |
| `results/tables/hybrid_qnn_benchmark.csv` | 465 B |
| `results/tables/hyperparameter_sensitivity.csv` | 7.61 KB |
| `results/tables/hypothesis_evaluation.csv` | 1.22 KB |
| `results/tables/nb05_noise_summary.csv` | 1.53 KB |
| `results/tables/noise_pilot_results.csv` | 4.83 KB |
| `results/tables/noise_robustness_results.csv` | 45.73 KB |
| `results/tables/noise_scenario_results.csv` | 5.49 KB |
| `results/tables/noise_uncertainty_results.csv` | 2.79 KB |
| `results/tables/pareto_frontier_results.csv` | 2.98 KB |
| `results/tables/phase4_ablation_results.csv` | 982 B |
| `results/tables/phase4_comprehensive_benchmarks.csv` | 5.66 KB |
| `results/tables/phase7_ablation_results.csv` | 10.45 KB |
| `results/tables/preliminary_ablation_results.csv` | 4.67 KB |
| `results/tables/quantum_baseline_results.csv` | 12.51 KB |
| `results/tables/resource_optimization_results.csv` | 5.56 KB |
| `results/tables/resource_performance_results.csv` | 5.65 KB |
| `results/tables/scalability_results.csv` | 1.46 KB |
| `results/tables/shot_experiment_results.csv` | 9.14 KB |
| `results/tables/simulator_hardware_comparison.csv` | 518 B |
| `results/tables/statistical_test_results.csv` | 1.80 KB |
| `results/tables/task4_drq_depth_study.csv` | 337 B |
| `results/tables/task5_hqcnn_comparison.csv` | 311 B |
| `results/tables/task6_noise_trainability.csv` | 2.76 KB |
| `results/tables/transpiled_circuit_resources.csv` | 1.46 KB |
| `results/processed/data_integrity_audit_report.json` | 3.24 KB |
| `results/processed/validated_experimental_data.csv` | 28.47 KB |
| `results/raw/adaptive_experiment_logs.json` | 105.64 KB |
| `results/raw/classical_baselines.json` | 6.14 KB |
| `results/raw/classical_experiment_logs.json` | 54.47 KB |
| `results/raw/final_experiment_logs.json` | 165 B |
| `results/raw/hypothesis_test_results.json` | 443 B |
| `results/raw/nb03_summary.json` | 363 B |
| `results/raw/nb04_summary.json` | 307 B |
| `results/raw/nb05_density_matrices_p001.json` | 906 B |
| `results/raw/noise_experiment_logs.json` | 771 B |
| `results/raw/notebook_execution_summary.json` | 303 B |
| `results/raw/phase7_ablation_logs.json` | 61 B |
| `results/raw/quantum_experiment_logs.json` | 42.35 KB |
| `results/raw/shot_experiment_logs.json` | 23 B |
| `results/figures/publication/fig01_system_architecture.pdf` | 16.89 KB |
| `results/figures/publication/fig01_system_architecture.png` | 80.45 KB |
| `results/figures/publication/fig01_system_architecture.svg` | 41.36 KB |
| `results/figures/publication/fig02_controller_flowchart.pdf` | 24.14 KB |
| `results/figures/publication/fig02_controller_flowchart.png` | 92.54 KB |
| `results/figures/publication/fig02_controller_flowchart.svg` | 47.86 KB |
| `results/figures/publication/fig03_quantum_circuit_schematic.pdf` | 17.67 KB |
| `results/figures/publication/fig03_quantum_circuit_schematic.png` | 85.12 KB |
| `results/figures/publication/fig03_quantum_circuit_schematic.svg` | 38.68 KB |
| `results/figures/publication/fig04_classical_vs_quantum.pdf` | 27.04 KB |
| `results/figures/publication/fig04_classical_vs_quantum.png` | 99.73 KB |
| `results/figures/publication/fig04_classical_vs_quantum.svg` | 62.55 KB |
| `results/figures/publication/fig05_proposed_vs_fixed_baselines.pdf` | 24.38 KB |
| `results/figures/publication/fig05_proposed_vs_fixed_baselines.png` | 75.93 KB |
| `results/figures/publication/fig05_proposed_vs_fixed_baselines.svg` | 53.74 KB |
| `results/figures/publication/fig06_macro_f1_vs_quantum_noise.pdf` | 28.25 KB |
| `results/figures/publication/fig06_macro_f1_vs_quantum_noise.png` | 123.58 KB |
| `results/figures/publication/fig06_macro_f1_vs_quantum_noise.svg` | 63.14 KB |
| `results/figures/publication/fig07_depth_vs_noise.pdf` | 26.57 KB |
| `results/figures/publication/fig07_depth_vs_noise.png` | 80.80 KB |
| `results/figures/publication/fig07_depth_vs_noise.svg` | 51.52 KB |
| `results/figures/publication/fig08_cnot_gate_savings.pdf` | 26.85 KB |
| `results/figures/publication/fig08_cnot_gate_savings.png` | 80.72 KB |
| `results/figures/publication/fig08_cnot_gate_savings.svg` | 52.51 KB |
| `results/figures/publication/fig09_circuit_depth_scaling.pdf` | 27.37 KB |
| `results/figures/publication/fig09_circuit_depth_scaling.png` | 121.79 KB |
| `results/figures/publication/fig09_circuit_depth_scaling.svg` | 58.59 KB |
| `results/figures/publication/fig10_ablation_breakdown.pdf` | 34.06 KB |
| `results/figures/publication/fig10_ablation_breakdown.png` | 155.22 KB |
| `results/figures/publication/fig10_ablation_breakdown.svg` | 85.73 KB |
| `results/figures/publication/fig11_pareto_frontiers.pdf` | 32.00 KB |
| `results/figures/publication/fig11_pareto_frontiers.png` | 115.86 KB |
| `results/figures/publication/fig11_pareto_frontiers.svg` | 71.20 KB |
| `results/figures/publication/fig12_noise_robustness_radar.pdf` | 31.40 KB |
| `results/figures/publication/fig12_noise_robustness_radar.png` | 276.40 KB |
| `results/figures/publication/fig12_noise_robustness_radar.svg` | 68.51 KB |
| `results/figures/publication/fig13_shot_convergence.pdf` | 28.26 KB |
| `results/figures/publication/fig13_shot_convergence.png` | 108.84 KB |
| `results/figures/publication/fig13_shot_convergence.svg` | 51.08 KB |
| `results/figures/publication/fig14_computational_scalability.pdf` | 27.61 KB |
| `results/figures/publication/fig14_computational_scalability.png` | 127.89 KB |
| `results/figures/publication/fig14_computational_scalability.svg` | 57.97 KB |
| `results/figures/publication/fig15_training_convergence.pdf` | 30.72 KB |
| `results/figures/publication/fig15_training_convergence.png` | 141.48 KB |
| `results/figures/publication/fig15_training_convergence.svg` | 64.88 KB |
| `results/figures/publication/fig16_forest_plot_differences.pdf` | 26.62 KB |
| `results/figures/publication/fig16_forest_plot_differences.png` | 75.58 KB |
| `results/figures/publication/fig16_forest_plot_differences.svg` | 53.49 KB |
| `results/figures/publication/fig17_effect_size_comparison.pdf` | 31.33 KB |
| `results/figures/publication/fig17_effect_size_comparison.png` | 94.41 KB |
| `results/figures/publication/fig17_effect_size_comparison.svg` | 59.14 KB |
| `results/figures/publication/fig18_statistical_heatmap.pdf` | 23.36 KB |
| `results/figures/publication/fig18_statistical_heatmap.png` | 91.40 KB |
| `results/figures/publication/fig18_statistical_heatmap.svg` | 54.56 KB |
| `results/figures/publication/fig19_computational_resources.pdf` | 24.22 KB |
| `results/figures/publication/fig19_computational_resources.png` | 73.81 KB |
| `results/figures/publication/fig19_computational_resources.svg` | 50.46 KB |
| `results/figures/publication/fig20_noise_uncertainty.pdf` | 23.56 KB |
| `results/figures/publication/fig20_noise_uncertainty.png` | 79.29 KB |
| `results/figures/publication/fig20_noise_uncertainty.svg` | 53.01 KB |
| `results/figures/hardware/hw_fig01_processor_connectivity.pdf` | 12.67 KB |
| `results/figures/hardware/hw_fig01_processor_connectivity.png` | 58.25 KB |
| `results/figures/hardware/hw_fig01_processor_connectivity.svg` | 24.39 KB |
| `results/figures/hardware/hw_fig02_logical_vs_transpiled_gates.pdf` | 25.72 KB |
| `results/figures/hardware/hw_fig02_logical_vs_transpiled_gates.png` | 89.74 KB |
| `results/figures/hardware/hw_fig02_logical_vs_transpiled_gates.svg` | 57.28 KB |
| `results/figures/hardware/hw_fig03_circuit_depth_expansion.pdf` | 25.29 KB |
| `results/figures/hardware/hw_fig03_circuit_depth_expansion.png` | 89.30 KB |
| `results/figures/hardware/hw_fig03_circuit_depth_expansion.svg` | 58.98 KB |
| `results/figures/hardware/hw_fig04_simulator_vs_calibrated_performance.pdf` | 25.39 KB |
| `results/figures/hardware/hw_fig04_simulator_vs_calibrated_performance.png` | 81.65 KB |
| `results/figures/hardware/hw_fig04_simulator_vs_calibrated_performance.svg` | 53.59 KB |
| `results/figures/hardware/hw_fig05_shot_noise_variability.pdf` | 26.85 KB |
| `results/figures/hardware/hw_fig05_shot_noise_variability.png` | 107.72 KB |
| `results/figures/hardware/hw_fig05_shot_noise_variability.svg` | 59.22 KB |
| `results/figures/hardware/hw_fig06_hardware_cnot_savings.pdf` | 26.50 KB |
| `results/figures/hardware/hw_fig06_hardware_cnot_savings.png` | 93.61 KB |
| `results/figures/hardware/hw_fig06_hardware_cnot_savings.svg` | 56.17 KB |
| `results/figures/phase4_ablation_comparison.png` | 118.07 KB |
| `results/figures/phase4_noise_resilience_curves.png` | 318.56 KB |
| `results/figures/phase4_pareto_accuracy_vs_gates.png` | 162.32 KB |
| `results/figures/phase5_circuit_architectures.png` | 138.83 KB |
| `results/figures/phase5_depth_vs_performance.png` | 214.09 KB |
| `results/figures/phase5_entanglement_ablation.png` | 118.55 KB |
| `results/figures/phase5_learning_curves_vqc_vs_drq.png` | 261.39 KB |
| `results/figures/phase5_noise_resilience_curves.png` | 299.73 KB |
| `results/figures/phase5_pareto_accuracy_vs_resources.png` | 182.08 KB |
| `results/figures/phase5_quantum_kernel_matrices.png` | 233.53 KB |
| `results/figures/phase6_ablation_comparison.png` | 142.16 KB |
| `results/figures/phase6_controller_flowchart.png` | 121.48 KB |
| `results/figures/phase6_pareto_frontiers.png` | 115.04 KB |
| `results/figures/phase6_performance_vs_noise.png` | 339.23 KB |
| `results/figures/phase6_selected_depth_vs_noise.png` | 121.09 KB |
| `results/figures/phase6_system_architecture.png` | 220.67 KB |
| `results/figures/phase8_dataset_distributions.png` | 758.54 KB |
| `results/figures/task4_moons_decision_boundaries.png` | 331.84 KB |
| `results/figures/task4_moons_learning_curves.png` | 190.69 KB |
| `results/figures/task5_hqcnn_training_curves.png` | 344.75 KB |
| `results/figures/task6_gradient_variance_decay.png` | 480.10 KB |
| `results/figures/task6_variance_vs_depth.png` | 207.00 KB |

### 03_Source_Code_and_Configurations.zip (151 files, Orig: 1.00 MB, ZIP: 333.53 KB)

| Archive Path | Original Size |
|---|---:|
| `README.md` | 2.53 KB |
| `pyproject.toml` | 571 B |
| `requirements.txt` | 2.68 KB |
| `requirements-dev.txt` | 224 B |
| `docs/installation.md` | 1.83 KB |
| `src/__init__.py` | 51 B |
| `src/adaptive_circuits/__init__.py` | 653 B |
| `src/adaptive_circuits/adaptive_qnn.py` | 11.53 KB |
| `src/adaptive_circuits/noise_aware_drq.py` | 12.60 KB |
| `src/classical_models/__init__.py` | 1.30 KB |
| `src/classical_models/gradient_boosting.py` | 947 B |
| `src/classical_models/logistic_regression.py` | 949 B |
| `src/classical_models/mlp.py` | 4.17 KB |
| `src/classical_models/pytorch_dnn.py` | 4.31 KB |
| `src/classical_models/random_forest.py` | 867 B |
| `src/classical_models/rff_baseline.py` | 4.30 KB |
| `src/classical_models/svm_baseline.py` | 2.74 KB |
| `src/datasets/__init__.py` | 360 B |
| `src/datasets/dataset_loader.py` | 10.60 KB |
| `src/evaluation/__init__.py` | 233 B |
| `src/evaluation/metrics.py` | 2.59 KB |
| `src/hardware_validation/__init__.py` | 681 B |
| `src/hardware_validation/circuit_converter.py` | 1.42 KB |
| `src/hardware_validation/hardware_simulator.py` | 1.75 KB |
| `src/hardware_validation/noise_model_builder.py` | 1.85 KB |
| `src/hardware_validation/transpiler.py` | 2.39 KB |
| `src/hybrid_models/__init__.py` | 247 B |
| `src/hybrid_models/hybrid_qnn.py` | 6.96 KB |
| `src/noise_models/__init__.py` | 1.51 KB |
| `src/noise_models/noise_channels.py` | 19.16 KB |
| `src/optimization/__init__.py` | 712 B |
| `src/optimization/controller.py` | 7.77 KB |
| `src/optimization/resource_optimizer.py` | 3.23 KB |
| `src/preprocessing/__init__.py` | 0 B |
| `src/preprocessing/data_loader.py` | 16.67 KB |
| `src/quantum_models/__init__.py` | 1.72 KB |
| `src/quantum_models/data_reuploading.py` | 6.93 KB |
| `src/quantum_models/feature_maps.py` | 9.43 KB |
| `src/quantum_models/qnn.py` | 8.85 KB |
| `src/quantum_models/quantum_kernel.py` | 5.90 KB |
| `src/quantum_models/vqc.py` | 7.15 KB |
| `src/quantum_models/vqc_basic.py` | 6.77 KB |
| `src/statistical_analysis/__init__.py` | 1.04 KB |
| `src/statistical_analysis/bootstrap.py` | 1.82 KB |
| `src/statistical_analysis/descriptive.py` | 1.56 KB |
| `src/statistical_analysis/effect_sizes.py` | 1.43 KB |
| `src/statistical_analysis/hypothesis_testing.py` | 3.29 KB |
| `src/statistical_analysis/multiple_testing.py` | 1.99 KB |
| `src/statistical_analysis/pareto.py` | 1.93 KB |
| `src/training/__init__.py` | 24 B |
| `src/training/trainer.py` | 5.17 KB |
| `src/utils/__init__.py` | 21 B |
| `src/utils/math_foundations.py` | 7.00 KB |
| `scripts/bell_state_experiment.py` | 8.86 KB |
| `scripts/build_and_run_phase10_notebooks.py` | 7.98 KB |
| `scripts/build_and_run_phase9_notebooks.py` | 6.72 KB |
| `scripts/build_phase11_manuscripts.py` | 38.67 KB |
| `scripts/build_phase12_qa_package.py` | 23.29 KB |
| `scripts/build_phase13_submission_package.py` | 24.37 KB |
| `scripts/build_phase5_notebooks.py` | 15.38 KB |
| `scripts/build_phase6_notebooks.py` | 14.70 KB |
| `scripts/build_phase7_notebooks.py` | 11.26 KB |
| `scripts/generate_figures.py` | 18.32 KB |
| `scripts/generate_hardware_figures.py` | 6.94 KB |
| `scripts/generate_notebooks.py` | 22.72 KB |
| `scripts/generate_novelty_comparison.py` | 12.23 KB |
| `scripts/generate_phase4_notebooks.py` | 8.49 KB |
| `scripts/generate_phase5_figures.py` | 14.20 KB |
| `scripts/generate_phase6_figures.py` | 13.92 KB |
| `scripts/generate_phase7_figures.py` | 15.96 KB |
| `scripts/generate_publication_figures.py` | 11.63 KB |
| `scripts/generate_publication_figures_suite.py` | 20.50 KB |
| `scripts/generate_publication_tables.py` | 15.78 KB |
| `scripts/populate_literature_matrix.py` | 69.13 KB |
| `scripts/run_ablation.py` | 7.86 KB |
| `scripts/run_ablation_studies.py` | 17.14 KB |
| `scripts/run_adaptive_pilot.py` | 12.32 KB |
| `scripts/run_baselines.py` | 10.45 KB |
| `scripts/run_classical_baselines.py` | 11.53 KB |
| `scripts/run_experiments.py` | 12.92 KB |
| `scripts/run_final_evaluation.py` | 9.07 KB |
| `scripts/run_final_experiments.py` | 18.90 KB |
| `scripts/run_hardware_validation.py` | 7.32 KB |
| `scripts/run_hybrid_experiments.py` | 4.07 KB |
| `scripts/run_noise_experiments.py` | 27.02 KB |
| `scripts/run_noise_pilots.py` | 6.63 KB |
| `scripts/run_notebooks_direct.py` | 5.20 KB |
| `scripts/run_pareto_analysis.py` | 6.28 KB |
| `scripts/run_phase5_notebooks.py` | 2.87 KB |
| `scripts/run_phase6_notebooks.py` | 3.10 KB |
| `scripts/run_phase7_ablations_and_gradients.py` | 19.28 KB |
| `scripts/run_phase7_notebooks.py` | 3.37 KB |
| `scripts/run_preliminary_ablations.py` | 8.56 KB |
| `scripts/run_quantum_baselines.py` | 14.79 KB |
| `scripts/run_quantum_models.py` | 223 B |
| `scripts/run_resource_optimization.py` | 10.48 KB |
| `scripts/run_scalability_experiments.py` | 4.30 KB |
| `scripts/run_shot_experiments.py` | 6.41 KB |
| `scripts/run_statistical_analysis.py` | 12.47 KB |
| `scripts/transpile_quantum_circuits.py` | 3.58 KB |
| `scripts/validate_experimental_data.py` | 4.77 KB |
| `scripts/verify_hardware_access.py` | 2.63 KB |
| `scripts/verify_setup.py` | 5.36 KB |
| `tests/conftest.py` | 681 B |
| `tests/test_adaptive_circuit.py` | 2.27 KB |
| `tests/test_adaptive_controller.py` | 2.76 KB |
| `tests/test_classical_baselines.py` | 7.29 KB |
| `tests/test_confidence_intervals.py` | 927 B |
| `tests/test_data_loader.py` | 10.05 KB |
| `tests/test_day1.py` | 1.38 KB |
| `tests/test_effect_sizes.py` | 1.05 KB |
| `tests/test_hardware_circuit_conversion.py` | 1.32 KB |
| `tests/test_hardware_resource_counting.py` | 1.19 KB |
| `tests/test_hardware_result_parsing.py` | 1.21 KB |
| `tests/test_math_foundations.py` | 3.15 KB |
| `tests/test_noise_models.py` | 11.67 KB |
| `tests/test_pareto_analysis.py` | 1.14 KB |
| `tests/test_phase4_classical_pipeline.py` | 5.55 KB |
| `tests/test_phase5_quantum_baselines.py` | 6.37 KB |
| `tests/test_quantum_foundations.py` | 8.05 KB |
| `tests/test_quantum_models.py` | 7.88 KB |
| `tests/test_resource_constraints.py` | 2.42 KB |
| `tests/test_resource_optimization.py` | 6.43 KB |
| `tests/test_robustness_loss.py` | 4.67 KB |
| `tests/test_statistical_analysis.py` | 2.25 KB |
| `configs/ablation_studies.yaml` | 4.63 KB |
| `configs/adaptive.yaml` | 423 B |
| `configs/adaptive_architecture.yaml` | 1.64 KB |
| `configs/adaptive_experiments.yaml` | 2.06 KB |
| `configs/baseline.yaml` | 366 B |
| `configs/classical_baselines.yaml` | 1.06 KB |
| `configs/datasets.yaml` | 1.25 KB |
| `configs/final_evaluation.yaml` | 825 B |
| `configs/final_experiments.yaml` | 1.63 KB |
| `configs/hardware_resource_budget.yaml` | 263 B |
| `configs/hardware_validation.yaml` | 875 B |
| `configs/hybrid_models.yaml` | 586 B |
| `configs/noise.yaml` | 669 B |
| `configs/noise_experiments.yaml` | 3.65 KB |
| `configs/noise_models.yaml` | 5.81 KB |
| `configs/publication_figures.yaml` | 2.15 KB |
| `configs/quantum.yaml` | 355 B |
| `configs/quantum_baselines.yaml` | 1.24 KB |
| `configs/resource_constraints.yaml` | 1.19 KB |
| `configs/scalability_experiments.yaml` | 579 B |
| `configs/shot_experiments.yaml` | 711 B |
| `configs/statistical_analysis.yaml` | 1.66 KB |
| `experiments/run_comprehensive_benchmarks.py` | 28.12 KB |
| `experiments/task4_perez_salinas_replication.py` | 9.78 KB |
| `experiments/task5_hqcnn_experiment.py` | 12.35 KB |
| `experiments/task6_noise_trainability_analysis.py` | 10.76 KB |

### 04_Research_Audit_and_Reports.zip (34 files, Orig: 229.50 KB, ZIP: 94.46 KB)

| Archive Path | Original Size |
|---|---:|
| `RESEARCH_PROGRESS.md` | 15.56 KB |
| `FINAL_RESEARCH_COMPLETION_REPORT.md` | 2.48 KB |
| `RESEARCH_AUDIT_REPORT.md` | 14.67 KB |
| `PHASE_COMPLETION_REPORT.md` | 7.98 KB |
| `MASTER_TASK_TRACKER.md` | 28.83 KB |
| `NEXT_ACTION_PLAN.md` | 3.77 KB |
| `FINAL_SUBMISSION_READINESS_REPORT.md` | 420 B |
| `REMAINING_BLOCKERS.md` | 800 B |
| `research_paper/quality_assurance/Citation_Verification_Report.md` | 2.97 KB |
| `research_paper/quality_assurance/Claim_Evidence_Matrix.csv` | 4.19 KB |
| `research_paper/quality_assurance/Data_Leakage_Audit_Report.md` | 906 B |
| `research_paper/quality_assurance/Final_Research_Audit_Report.md` | 2.14 KB |
| `research_paper/quality_assurance/Manuscript_Revision_Report.md` | 431 B |
| `research_paper/quality_assurance/Mathematical_Verification_Report.md` | 1.50 KB |
| `research_paper/quality_assurance/Novelty_Verification_Report.md` | 1.56 KB |
| `research_paper/quality_assurance/Numerical_Result_Verification.csv` | 1.96 KB |
| `research_paper/quality_assurance/Publication_Readiness_Assessment.md` | 1.59 KB |
| `research_paper/quality_assurance/Remaining_Blockers.md` | 800 B |
| `research_paper/quality_assurance/Reproducibility_Audit_Report.md` | 770 B |
| `research_paper/quality_assurance/Research_Integrity_Report.md` | 877 B |
| `research_paper/quality_assurance/Reviewer_Response_Matrix.csv` | 958 B |
| `research_paper/quality_assurance/Security_Audit_Report.md` | 662 B |
| `research_paper/quality_assurance/Simulated_Peer_Review_Report.md` | 2.27 KB |
| `research_paper/quality_assurance/Source_Code_Audit_Report.md` | 828 B |
| `research_paper/quality_assurance/Statistical_Integrity_Report.md` | 802 B |
| `literature_review/literature_matrix.csv` | 44.13 KB |
| `literature_review/novelty_comparison.csv` | 7.62 KB |
| `literature_review/research_gaps.md` | 6.91 KB |
| `literature_review/search_protocol.md` | 5.34 KB |
| `docs/simulated_peer_review_report.md` | 6.40 KB |
| `docs/phase9_simulated_peer_review_report.md` | 4.00 KB |
| `docs/hardware_access.md` | 737 B |
| `docs/research_diary.md` | 53.47 KB |
| `docs/research_roadmap.md` | 1.39 KB |

### 05_Journal_Submission_Package.zip (33 files, Orig: 658.90 KB, ZIP: 582.57 KB)

| Archive Path | Original Size |
|---|---:|
| `JOURNAL_SELECTION_REPORT.md` | 1.24 KB |
| `FINAL_PUBLICATION_STRATEGY.md` | 622 B |
| `POST_SUBMISSION_TRACKER.md` | 1.04 KB |
| `docs/target_journal_matrix.md` | 3.06 KB |
| `research_paper/journal_selection/Journal_Scope_Analysis.md` | 1013 B |
| `research_paper/journal_selection/Journal_Selection_Report.md` | 1.24 KB |
| `research_paper/journal_selection/Journal_Shortlist.csv` | 1.72 KB |
| `research_paper/journal_selection/Official_Source_Links.md` | 736 B |
| `research_paper/journal_selection/Publication_Fee_Verification.md` | 1.08 KB |
| `research_paper/journal_selection/Publication_Timeline_Report.md` | 619 B |
| `research_paper/journal_selection/Scopus_Verification_Report.md` | 1.31 KB |
| `research_paper/journal_submission/01_Manuscript.docx` | 43.12 KB |
| `research_paper/journal_submission/02_Manuscript.pdf` | 20.10 KB |
| `research_paper/journal_submission/03_Title_Page.docx` | 34.82 KB |
| `research_paper/journal_submission/04_Cover_Letter.docx` | 35.19 KB |
| `research_paper/journal_submission/05_Highlights.docx` | 34.86 KB |
| `research_paper/journal_submission/06_Author_Statement.docx` | 34.77 KB |
| `research_paper/journal_submission/07_Declaration_of_Interest.docx` | 34.64 KB |
| `research_paper/journal_submission/08_Author_Contributions.docx` | 34.65 KB |
| `research_paper/journal_submission/09_Funding_Statement.docx` | 34.55 KB |
| `research_paper/journal_submission/10_Data_Availability.docx` | 34.72 KB |
| `research_paper/journal_submission/11_Code_Availability.docx` | 34.66 KB |
| `research_paper/journal_submission/12_AI_Usage_Disclosure.md` | 873 B |
| `research_paper/journal_submission/13_Graphical_Abstract.png` | 231.05 KB |
| `research_paper/journal_submission/14_Supplementary_Materials.pdf` | 1.85 KB |
| `research_paper/journal_submission/15_References.bib` | 21.58 KB |
| `research_paper/journal_submission/18_Submission_Checklist.md` | 886 B |
| `research_paper/journal_submission/19_Suggested_Reviewers.md` | 1.10 KB |
| `research_paper/journal_submission/20_Journal_Submission_Guide.md` | 1.58 KB |
| `research_paper/cover_letter.md` | 2.70 KB |
| `research_paper/highlights.md` | 1.16 KB |
| `research_paper/author_contributions.md` | 1.69 KB |
| `research_paper/submission_checklist.md` | 4.78 KB |

