# Analysis release 3.2-rc2

This release accompanies the corrected manuscript by Tangella Nagaraju. It reproduces the analysis of frozen Protocol v3.2 evidence. It does not perform inference, invoke a quantum service, fit a model or require original test examples. Use reproduce.py with Python 3.12. Do not execute development scripts in archive.

## Reading the evidence

| Article location | Local material | What is checked |
|---|---|---|
| Tables 1–7 | archive/configs and reference/tab01–03 | Study design and method context. The manuscript's Table 1 is a literature comparison. |
| Table 8 | data/classical.csv, data/policies.csv | Macro F1 from confusion counts and policy means at zero noise |
| Tables 9–10 and Figures 6–8 | data/policies.csv, data/validation.csv | Policy means, resource counts and paired observations |
| Table 11 | reference/tab10_midrank.csv | Ten matched seeds, Holm adjustment across six rates for each contrast and dataset |
| Tables 12–13 | data/ablations.csv, data/channels.csv | Matched candidate F1 values for each selection |
| Table 14 | data/aer.csv | Aggregated simulated F1 and premeasurement fidelity |
| Table 15 | reference/tab11_final_computational_overhead.csv | Saved timing estimates. The script does not recreate wall-clock timings. |
| Supplement S1–S17 | output/candidates.csv, policies.csv, ablations.csv, channels.csv | Group means and sample standard deviations for constructing supplementary tables |

The numbers in reference filenames are project identifiers. They do not track final manuscript table numbers.

## Interpretation and provenance

The archived protocol YAML is a historical pre-execution document. Its lock flag describes the pretest gate. The numeric files in data/ are saved outputs of the subsequent Stage E evaluation. Runtime limits were four qubits, ASAP depth 35, 24 CNOTs, 100 total gates and 80 parameters. Generic class defaults and historical configurations are not authoritative for these results. Selection uses gate, depth and sensitivity coefficients 0.15, 0.10 and 0.20. The experimental library, input splits and trained weights were not changed.

The released 168-row derived table replaces the original auxiliary signed-rank effect with average ranks for tied absolute differences. Zero pairs are removed and an empty effect is undefined. The change affects 27 Circles entries without changing the reported hypothesis tests. For the synthetic tasks read wilcoxon_p_holm. For fixed corpora read nb_p_holm. The latter is a repeated-holdout approximation. Do not use the synthetic corrected-t columns for primary inference. Bootstrap intervals on reused observations are descriptive.

The fourth-root Bell heuristic is retained as evaluated. It is not an exact calibration for this circuit. The additional-channel policy records are saved selections. The independent choice reconstruction covers the principal penalized policy at six depolarizing levels only.

## Versioning

If publishing, create a tagged version from the tested commit and record the exact commit in the paper. No archive DOI is assigned here. Rights are described in RIGHTS.md. Store generated figures and analysis outputs outside the source manifest. To update historical artifacts, create a new version and document its provenance instead of changing frozen evidence.
