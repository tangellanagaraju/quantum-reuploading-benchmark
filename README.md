# Resource-constrained architecture selection for quantum data re-uploading classifiers

Protocol v3.2 · Tangella Nagaraju

[Project repository](https://github.com/tangellanagaraju/quantum-reuploading-benchmark)

This repository reproduces the principal analysis from saved Stage E scores and pretest validation losses. No quantum backend, test partition, credentials or trained model is required. See [RELEASE.md](RELEASE.md) for the table map and calibration caveats. Run only the analysis below. The historical scripts in archive are for implementation inspection and can trigger training or test evaluation if invoked.

## Run locally
Use CPython 3.12 in a new virtual environment. From the unpacked repository root on Windows, use PowerShell.

```
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

On Linux or macOS use python3.12 -m venv .venv and substitute .venv/bin/python in the next two commands. The analysis was tested using Python 3.12.16 and the listed packages. Do not use Python optimization flags, which disable assertions. The packages in archive/environment.txt describe the separate original experiment host.

## Expected checks
SHA256SUMS covers the supplied source and evidence files. Preserve file bytes including line endings. Run from an unmodified extraction. The script checks 240 decisions, 168 comparisons, 24 further contrasts and agreement with saved summaries. It writes output/Fig6.pdf through Fig8.pdf, mean scores and statistical CSVs. Figures may differ in metadata or font rendering. At depolarizing probability 0.05, the penalized minus four-layer linear mean F1 changes round to −0.0752 for Moons and −0.0637 for Banknote.

## Evidence map
- data/validation.csv contains 2,880 pretest candidate losses and costs. In this grid, depth is the only binding hard constraint. The readout and resource definitions are in archive/src.
- data/candidates.csv holds 7,200 scores. policies, channels and ablations contain 2,640, 2,160 and 1,680 linked decisions. classical.csv stores 350 seed-level confusion summaries derived from predictions. aer.csv contains 60 simulator records. A misleading legacy simulator label was removed. Class predictions used automatic method selection and fidelity used density matrices.
- reference holds aggregate source tables. Timing, device cost, AUC and loss exports depend on the original run. Only summarized records are distributed. Recomputing raw predictions, training, preprocessing and timing is outside the scope of this release.
- The 168-row reference/tab10_midrank.csv uses average absolute ranks for ties after zero differences are dropped. This corrects 27 Circles rank-biserial values. Empty effects indicate no nonzero pair. The original archive remains unchanged. No change was made to tests, scores or thresholds. The primary inference uses Wilcoxon for synthetic tasks and corrected t probabilities for reused corpora. Interpret Holm adjustment within a single task and contrast across six rates. Breast Cancer is exploratory due to historical test overlap.
- The original implementation snapshot includes supporting and legacy modules. scripts and historical configs in archive document development and may refer to omitted private assets or earlier budgets. Use the frozen score files for this analysis. No claim of complete training reproduction is made.

## Dataset provenance
Banknote Authentication comes from https://doi.org/10.24432/C55P57 with 24 duplicate rows removed. Wisconsin Diagnostic Breast Cancer comes from https://doi.org/10.24432/C5DW2B via sklearn.datasets.load_breast_cancer. Respect source terms and cite both providers. No original individual data are redistributed. Independent synthetic samples used sklearn.datasets.make_moons and make_circles with 200 samples each, noise 0.15 and 0.10 respectively and circles factor 0.50. Seeds were 42, 123, 2024, 2025, 2026, 7, 13, 99, 256 and 512. Stratified 60/20/20 partitions were used. These details establish provenance. No dataset download is necessary to run the analysis.

## Citation and rights
See CITATION.cff. This is an unpublished research software candidate. See RIGHTS.md for reuse information. No public archive DOI or peer-review status is asserted.
