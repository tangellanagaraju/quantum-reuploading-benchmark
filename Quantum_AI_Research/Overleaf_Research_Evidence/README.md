# Overleaf Research Evidence Bundle (Phase 13A Corrected v2 Pilot)

**Research Title:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Generated:** 2026-12-01  
**Protocol Version:** `v3.0-revised-pilot` (`configs/revised_protocol_v3.yaml`)  
**Held-Out Test Partition:** **LOCKED (`test_split_accessed: false`)**

---

## Mandatory Scientific Scope Notice for Manuscript Drafting (Overleaf / ChatGPT)

1. **Zero Data Leakage & Locked Test Set:** Every verified experiment in `04_verified_pilot_results_v2/` uses strictly the Train/Validation partitions (`n=2` pilot seeds `[42, 123]` on `breast_cancer` and `moons`). Do **not** describe these figures as held-out test scores or 10-seed confirmatory tests until user authorization completes `results_v2/full/` and unlocks `results_v2/test/`.
2. **Quarantined v1 Numbers Excluded from Claims:** Pre-correction numbers (`0.956`, `0.921`, `0.742`, hardcoded `0.915`, `0.729 vs 0.8347`, legacy `fig04..fig20`) are excluded from primary evidence and stored only in `08_legacy_v1_quarantined_audit/` for methodological auditability.
3. **Simulated Transmon Noise:** Results in `pilot_hardware_inspired_results.csv` represent open-system Qiskit Aer density-matrix simulations under **assumed representative superconducting transmon parameters** ($T_1=50\,\mu\text{s}, T_2=70\,\mu\text{s}, p_{\text{cx}}=0.010$), not timestamped IBM Quantum physical hardware runs.
4. **Honest Trade-Offs Observed:** Multi-objective pruning eliminates 100% of CNOTs on `breast_cancer` at $p=0.050$ while retaining `0.9569` Macro F1, whereas aggressive pruning on `moons` at $p \ge 0.020$ drops Macro F1 by `-5.0%` (`0.9374` vs `0.9875`), and the single-basis $ZZ$ Bell probe is blind to pure phase damping. Both findings are part of the verified scientific record in `Claim_Evidence_Matrix_v2.csv`.

---

## Folder Structure

- `Claim_Evidence_Matrix_v2.csv` — Direct traceability matrix binding each permissible claim to verified CSVs and logs.
- `FILE_MANIFEST.md` — Exact inventory and file sizes of every item in this archive.
- `01_audit_and_verification_reports/` — All 8 Phase 13A engineering and scientific audit reports.
- `02_protocol_and_configs/` — Frozen Revised Protocol v3.0 and YAML configuration files.
- `03_methodology_and_math/` — Verified mathematical formulation, background, algorithm pseudocode, and complexity analysis (`0` hits for legacy stale metrics).
- `04_verified_pilot_results_v2/` — Revalidated pilot CSV tables (`2` seeds, `12` candidates, `5` policies, Bell probe, Aer checkpoints, exploratory statistics) + `Table_Captions_v2.md`.
- `05_execution_logs/` — Machine-readable pilot execution metadata and full pytest regression log (**244 passed, 1 warning in 105.08s**).
- `06_publication_figures/` — Verified v2 pilot figures (`PDF`, `PNG` 300 DPI, `SVG`), structural architecture diagrams, and `Figure_Captions_v2.md`.
- `07_bibliography/` — Authentic 45-entry `references.bib` and `supplementary.tex`.
- `08_legacy_v1_quarantined_audit/` — Preserved broken v1 outputs (`hypothesis_test_results.json`, etc.) strictly for historical comparison in error-analysis audits.
- `09_verified_source_code/` — Corrected `src/` Python modules, `v2` pilot/analysis runners, and `tests/test_training_gradients.py`.
