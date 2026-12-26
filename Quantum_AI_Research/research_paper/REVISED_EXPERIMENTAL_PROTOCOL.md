# Revised Experimental Protocol (Version 3.0 — Phase 13A Revalidation)

**Researcher:** Tangella Nagaraju  
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Date:** 2026-12-01  
**Supersedes:** `research_paper/experimental_protocol.md` (v2.0, preserved untouched for auditability)  
**Held-Out Test Partition Policy:** **LOCKED UNTIL EXPLICIT RESEARCHER APPROVAL**

---

## 1. Summary of Changes from Protocol v2.0

| Area | Protocol v2.0 Issue | Protocol v3.0 Correction |
|---|---|---|
| **Quantum Training** | `float()` casts broke autograd; inverted `< 0.0` prediction sign; only 5 epochs on 10 subsamples | Clean PennyLane `autograd`/`backprop` on full train split (`epochs=25`, `lr=0.06`), aligned BCE loss + `sigmoid(3*(ev + bias))` prediction (`y=1 -> logit >= 0`) |
| **Architecture Selection** | Hardcoded threshold `if/elif` rule; `w_L2` reused after removing CNOTs | Genuine validation-based `NoiseAwareController` over 12 candidates (`L in {1,2,4,6} x {none, linear, circular}`), independently trained per architecture |
| **Baseline Coverage** | Missing majority-class dummy and policy ablations | Adds Majority-Class baseline, Rule-Based, Noise-Unaware, Resource-Unaware, Per-Noise Val-Tuned, and Tuned Classical baselines |
| **Noise Calibration** | Naive algebraic multiplier pretending to be Bell probe | Real shot-based/mixed Bell-state parity circuit with explicit shot variance and channel non-identifiability disclosure |
| **Hardware Simulation** | Untrained random weights, hardcoded `0.915` ideal F1, assumed calibration wording | Loads trained model checkpoints, computes true ideal vs noisy F1 & exact density-matrix fidelity under identical parameters; labeled **hardware-inspired simulation** |
| **Statistical Design** | 5 seeds; pooled dependent noise levels in `hypothesis_test_results.json` | 10 independent seeds (`n=10` paired observations per condition); no pooling across noise rates; Holm-Bonferroni correction across conditions |

---

## 2. Primary Research Hypotheses & Primary Metric

- **Primary Evaluation Metric:** **Macro F1-Score** (`val_macro_f1`), supported by **Balanced Accuracy**, **Matthews Correlation Coefficient (MCC)**, **ROC-AUC**, **Two-Qubit CNOT Count**, **Physical/Logical Circuit Depth**, and **Multi-Objective Score $J$**.
- **Primary Hypothesis ($H_1$):** Within a fixed resource budget and per calibrated noise condition $p \in \{0.005, 0.010, 0.020, 0.050\}$, the validation-driven `Objective_NA_ADR_HQNN` controller achieves non-inferior or superior Macro F1 relative to `FixedDRQ_L4` while consuming fewer two-qubit CNOT gates across $n=10$ independent seeds.
- **Secondary Hypothesis ($H_2$):** Under matched parameter budgets and noiseless conditions ($p=0.0$), compact quantum data re-uploading models do not outperform strong classical baselines (`SVM_RBF`, `MLP`), establishing realistic NISQ parity boundaries rather than quantum advantage.

---

## 3. Datasets, Splits & Zero-Leakage Pipeline

1. **Wisconsin Diagnostic Breast Cancer** ($N=569$, 30 raw features $\to$ 4 PCA components scaled to $[0, \pi]$, $n_q=4$ qubits)
2. **Synthetic Two Moons** ($N=300$, 2 features scaled to $[0, \pi]$, $n_q=2$ qubits)
3. **Concentric Circles** ($N=300$, 2 features scaled to $[0, \pi]$, $n_q=2$ qubits)

- **Splits:** Stratified 60% Train / 20% Validation / 20% Held-Out Test per seed.
- **Leakage Prevention:** `MinMaxScaler` and `PCA` fitted strictly on Train split; Validation used exclusively for early stopping, hyperparameter tuning, and architecture controller selection; Held-Out Test remains sealed (`LOCKED`).

---

## 4. Candidate Architectures, Controller Policies & Budgets

- **Candidate Space (12 architectures per dataset):**
  - Encoding blocks: $L \in \{1, 2, 4, 6\}$
  - Entanglement topologies: `["none", "linear", "circular"]` (note: for $n_q=2$, `linear` uses 1 CNOT/layer and `circular` uses 2 CNOTs/layer)
- **Resource Budget:** `max_circuit_depth=35`, `max_cnot_gates=24`, `max_total_gates=100`, `max_trainable_parameters=80`, penalties $\lambda_g=0.15, \lambda_d=0.10, \lambda_r=0.20$.
- **Policies Benchmarked:**
  1. `FixedDRQ_L1`, `FixedDRQ_L2`, `FixedDRQ_L4`, `FixedDRQ_L6` (linear entanglement)
  2. `RuleBased_AdaptiveDRQ` (deterministic noise thresholds)
  3. `Objective_NA_ADR_HQNN` (proposed validation-based multi-objective controller)
  4. `NoiseUnaware_Selection` (selected at $p=0.0$ only)
  5. `ResourceUnaware_Selection` ($\lambda_g=\lambda_d=\lambda_r=0$ at each $p$)
  6. `PerNoise_ValTuned` (pure validation-loss optimum per $p$)
  7. Classical Baselines: `DummyMajority`, `LogisticRegression`, `SVM_RBF`, `RandomForest`, `ParameterMatchedNN`, `StandardMLP`

---

## 5. Independent Repetitions & Statistical Plan

- **Random Seeds ($N=10$):** `[42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512]`.
- **Experimental Unit:** Each `(dataset, seed)` pair forms one independent paired block. Metrics are compared **strictly within each `(dataset, noise_rate)` cell** ($n=10$ pairs), never pooling across correlated noise levels.
- **Hypothesis Tests:** Two-sided paired Wilcoxon signed-rank test and paired Student's $t$-test (with Shapiro-Wilk normality check), Holm-Bonferroni + Benjamini-Hochberg FDR multiple-comparison corrections across tested noise levels, paired Cohen's $d_z$, rank-biserial $r_{\mathrm{rb}}$, and 95% paired bootstrap confidence intervals ($B=2000$).
- **Exclusion Criteria:** Any training run producing `NaN`/`Inf` gradients or failed convergence is logged explicitly in failure logs and reported transparently without silent dropping.

---

## 6. Computational Budget Estimate (Pilot vs. Full 10-Seed Execution)

Let each trained `(L, entanglement)` quantum candidate over `epochs=25` on Breast Cancer (`N_train <= 120` or full `341`? Let's measure actual wall-clock runtime directly in the Phase 13A Pilot!) take $t_{\mathrm{cand}}$ seconds.
- **Pilot Benchmark (Current Checkpoint):** 2 seeds (`[42, 123]`), `breast_cancer` ($n_q=4$) & `moons` ($n_q=2$), 4 noise rates (`[0.0, 0.005, 0.020, 0.050]`), subset `train_cap=80` / full train check, 12 candidate architectures per seed $\to$ directly measures exact wall-clock seconds per candidate, per policy, and per hardware-inspired Aer run before requesting full 10-seed authorization!
