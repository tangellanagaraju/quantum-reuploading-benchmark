# Revised Experimental Protocol (Version 3.0 — Phase 13A Revalidation)

**Researcher:** Tangella Nagaraju  
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Date:** 2026-12-01  
**Supersedes:** `research_paper/experimental_protocol.md` (v2.0, preserved untouched for auditability)  
**Machine-Readable Config:** `configs/revised_protocol_v3.yaml`  
**Mirrored Copy:** `research_paper/REVISED_EXPERIMENTAL_PROTOCOL.md`  
**Held-Out Test Partition Policy:** **LOCKED UNTIL EXPLICIT RESEARCHER APPROVAL**

---

## 1. Summary of Changes from Protocol v2.0

| Area | Protocol v2.0 Issue | Protocol v3.0 Correction |
|---|---|---|
| **Quantum Training** | `float()` casts broke autograd; inverted `< 0.0` prediction sign; only 5 epochs on 10 subsamples | Clean PennyLane `autograd`/`backprop` on full train split (`epochs=25`, `batch_size=16`, `lr=0.06`, `patience=8`), aligned `logaddexp` BCE loss + `sigmoid(3*(ev + bias))` prediction (`y=1 -> logit >= 0`) |
| **Architecture Selection** | Hardcoded threshold `if/elif` rule; `w_L2` reused after removing CNOTs | Genuine validation-based `NoiseAwareController` over 12 candidates (`L in {1,2,4,6} x {none, linear, circular}`), independently trained per architecture |
| **Baseline Coverage** | Missing majority-class dummy and policy ablations | Adds `DummyMajority`, `LogisticRegression`, `SVM_RBF`, `RandomForest`, `ParameterMatchedNN`, `StandardMLP`, plus `rule_based`, `noise_unaware`, `resource_unaware`, `per_noise_val_tuned`, and `FixedDRQ_L1/L2/L4/L6` |
| **Noise Calibration** | Naive algebraic multiplier pretending to be Bell probe | Real shot-based/mixed Bell-state parity circuit (`run_bell_state_noise_probe`) with explicit shot variance and channel non-identifiability disclosure |
| **Hardware Simulation** | Untrained random weights, hardcoded `0.915` ideal F1, assumed calibration wording | Loads saved `.npz`/`.json` trained model checkpoints, computes true ideal vs noisy Aer F1 & exact density-matrix fidelity under identical parameters; labeled **hardware-inspired simulation** |
| **Statistical Design** | 5 seeds; pooled dependent noise levels in `hypothesis_test_results.json` | 10 independent seeds (`n=10` paired observations per condition); no pooling across noise rates; Holm-Bonferroni & Benjamini-Hochberg FDR corrections across tested noise levels |

---

## 2. Primary Research Hypotheses & Primary Metric

- **Primary Evaluation Metric:** **Macro F1-Score** (`val_macro_f1`), supported by **Balanced Accuracy** (`val_balanced_accuracy`), **Matthews Correlation Coefficient (`val_mcc`)**, **ROC-AUC** (`val_roc_auc`), **Two-Qubit CNOT Count**, **Circuit Depth**, **Selection Overhead (`selection_time_s`)**, and **Multi-Objective Score $J$**.
- **Primary Hypothesis ($H_1$):** Within a fixed resource budget and per calibrated noise condition $p \in \{0.005, 0.010, 0.020, 0.050\}$, the validation-driven `objective_adaptive` (`Objective_NA_ADR_HQNN`) controller achieves non-inferior or superior Macro F1 relative to `FixedDRQ_L4` while consuming fewer two-qubit CNOT gates across $n=10$ independent seeds.
- **Secondary Hypothesis ($H_2$):** Under matched parameter budgets and noiseless conditions ($p=0.0$), compact quantum data re-uploading models do not outperform strong classical baselines (`SVM_RBF`, `StandardMLP`), establishing realistic NISQ parity boundaries rather than claims of general quantum advantage.

---

## 3. Datasets, Splits & Zero-Leakage Pipeline

1. **Wisconsin Diagnostic Breast Cancer** ($N=569$, 30 raw features $\to$ 4 PCA components scaled to $[0, \pi]$, $n_q=4$ qubits)
2. **Synthetic Two Moons** ($N=300$, 2 features scaled to $[0, \pi]$, $n_q=2$ qubits)
3. **Concentric Circles** ($N=300$, 2 features scaled to $[0, \pi]$, $n_q=2$ qubits)

- **Splits:** Stratified 60% Train / 20% Validation / 20% Held-Out Test per seed.
- **Leakage Prevention:** `MinMaxScaler` and `PCA` fitted strictly on Train split (`src/preprocessing/data_loader.py`); Validation used exclusively for early stopping, hyperparameter tuning, and architecture controller selection; Held-Out Test remains sealed (`test_split_access: LOCKED_UNTIL_USER_APPROVAL`).

---

## 4. Candidate Architectures, Controller Policies & Budgets

- **Candidate Space (12 architectures per `(dataset, seed, noise_rate)`):**
  - Encoding blocks: $L \in \{1, 2, 4, 6\}$
  - Entanglement topologies: `["none", "linear", "circular"]` (for $n_q=2$, `linear` uses 1 CNOT/layer and `circular` uses 2 CNOTs/layer)
- **Resource Budget (`configs/revised_protocol_v3.yaml`):** `max_circuit_depth=35`, `max_cnot_gates=24`, `max_total_gates=100`, `max_trainable_parameters=80`, normalized bounds `D_max=35.0`, `G_max=24.0`, `P_max=80.0`, penalties $\lambda_g=0.15, \lambda_d=0.10, \lambda_r=0.20$.

---

## 5. Independent Repetitions & Statistical Plan

- **Pilot Seeds ($n=2$ — Executed):** `[42, 123]` across `breast_cancer` & `moons` at `noise_rates = [0.000, 0.005, 0.020, 0.050]`.
- **Full Sweep Seeds ($n=10$ — Pending Approval):** `[42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512]` across all 3 datasets and 6 noise rates `[0.000, 0.001, 0.005, 0.010, 0.020, 0.050]`.
- **Experimental Unit:** Each `(dataset, seed)` pair forms one independent paired block. Metrics are compared **strictly within each `(dataset, noise_rate)` cell**, never pooling across correlated noise levels.
- **Hypothesis Tests (Confirmatory $n=10$):** Two-sided paired Wilcoxon signed-rank test and paired Student's $t$-test (with Shapiro-Wilk check), Holm-Bonferroni & Benjamini-Hochberg FDR multiple-comparison adjustments across tested noise rates, paired Cohen's $d_z$, rank-biserial correlation, and 95% paired bootstrap confidence intervals ($B=2000$).

---

## 6. Empirical Computational Budget (`pilot_execution_metadata.json`)

- **Measured Pilot Runtime:** `1494.11s` (`24.90 min`) for 2 seeds $\times$ 2 datasets $\times$ 4 noise rates.
- **Extrapolated Full Unoptimized Runtime (10 seeds $\times$ 3 datasets $\times$ 6 noise rates):** `186.76 min` (~3.11 hours).
- **Authorization Rule:** Full sweep (`results_v2/full/`) and Held-Out Test evaluation (`test_split_access`) remain suspended/locked until explicit researcher authorization.
