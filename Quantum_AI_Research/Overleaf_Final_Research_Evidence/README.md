# Overleaf Final Research Evidence Package (Phase 13C — Protocol v3.1)

**Title:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Researcher:** Tangella Nagaraju  
**Generated:** 2026-12-02  
**Protocol Version:** `3.1-phase13c` | **Empirical Records:** `7,992` verified rows ($n=10$ seeds $	imes$ `3` datasets)  
**Held-Out Test Partition:** **LOCKED (`test_split_access: LOCKED_UNTIL_USER_APPROVAL`, `test_split_accessed: false`)**

---

## Authoring Rules for Manual Overleaf & ChatGPT Manuscript Development

1. **Follow `CLAIM_EVIDENCE_MATRIX.csv` Strictly:** Only state claims marked `VERIFIED` and `Suitable_for_Manuscript = YES`. Rejected items (`CLM-08`, `CLM-09` — held-out test metrics, noise-aware training, online Bell calibration, live QPU runs, universal quantum advantage) are prohibited until separately executed/approved.
2. **Validation Scope Disclosure:** All quantitative figures (`12_Publication_Figures/`) and LaTeX/CSV tables (`13_Publication_Tables/`) summarize **10-seed validation splits** under clean noiseless training + simulated Kraus/Aer evaluation (`55.15 min` runtime).
3. **Key Negative & Boundary Findings Must Stay Prominent:**
   - Strong classical baselines (`SVM_RBF`, 5-fold train-CV `Tuned_RFF`) match or outperform compact QNNs (`H_2`).
   - On `moons` at `p=0.050`, fixed penalties over-prune CNOTs to zero (`-0.0653` Macro F1 loss, $p_{\text{Holm}}=0.0234$), recoverable via unconstrained/unpenalized validation tuning (`0.9725`).
   - Single-basis Bell $ZZ$ parity cannot detect pure phase damping (`abs_error=0.0500`).
   - Deployment inference speedups (`5.7x` on Breast Cancer) require ~`8.5x` offline candidate-library training/evaluation compute.

## Folder Directory (`01` – `18`)
- `01_Project_Analysis/` – Executive summary, results summary, baseline definitions, claim-evidence matrix
- `02_Mathematical_Formulation/` – Exact source-aligned quantum, noise, loss, DAG accounting & optimization equations
- `03_Experimental_Protocol/` – Protocol v3.0/v3.1 specs & YAML configurations
- `04_Dataset_Information/` – Canonical `dataset_loader.py` audit (`569`, `200`, `200`) & Table 01
- `05_Classical_Baselines/` – Full `n=10` classical CSV & summary (`CompactMLP`, `Tuned_RFF`, etc.)
- `06_Quantum_Baselines/` – All `2,160` candidate architecture evaluations & Table 05
- `07_Proposed_Model_Results/` – All `2,160` policy comparison records, Table 06, & 10-seed Aer results
- `08_Noise_Robustness/` – Bell probe (`72` rows) & multi-channel robustness (`1,890` rows, `amplitude_damping`/`phase_damping`/`bit_flip`)
- `09_Ablation_Studies/` – Penalty & budget ablations (`1,260` rows) & Table 09
- `10_Statistical_Analysis/` – Statistical protocol review, `144` paired comparisons, CIs, effect sizes, Holm/FDR p-values
- `11_Resource_Analysis/` – All-24 circuit verification (`qml.specs`/Qiskit match) & computational overhead decomposition
- `12_Publication_Figures/` – All `15` figures (`PDF`, `SVG`, `300-DPI PNG`) + `FIGURE_MANIFEST.md`
- `13_Publication_Tables/` – All `12` `.csv` and `.tex` booktabs tables + provenance index
- `14_Verified_References/` – Authentic 45-entry `references.bib` + `REFERENCES_VERIFICATION_REPORT.md`
- `15_Source_Code/` – Corrected Python core, v3.1 pipeline, and regression tests
- `16_Execution_Logs/` – SHA-256 `EXPERIMENT_MANIFEST.json`, `v3_1_execution_metadata.json`, `v3_1_execution.log`, `270/270` pytest log
- `17_Research_Audit/` – Full Phase 13A/13B/13C correction reports & trackers
- `18_Final_Test_Readiness/` – Pre-test freeze report (`test_split_accessed: false`) & remaining blockers
