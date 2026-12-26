# Baseline, Controller & Paradigm Definition Report (Phase 13B)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-01  
**Audit Scope:** Tasks 4, 5, and 6 — Training vs. Selection Clarification, Non-Redundant Policy Taxonomy, and Corrected Classical Baselines.

---

## 1. Clarification of Architecture-Selection Methodology (Task 4)

To eliminate overclaiming in all research narratives:
1. **Clean Training Followed by Noise-Aware Validation Selection (Exact Method):**
   - Every candidate architecture $(L, E) \in \{1, 2, 4, 6\} \times \{\text{none}, \text{linear}, \text{circular}\}$ is trained **once on noiseless statevector simulation** (`default.qubit` with exact `autograd`/`backprop`, `epochs=25, batch_size=16, lr=0.06, patience=8`).
   - Saved checkpoints (`.npz`) are then evaluated on `X_val` across simulated depolarizing noise channels `default.mixed` using the **known true injected simulation probability `p`**, and `NoiseAwareController` performs **post-training discrete validation-based architecture selection**.
   - **Prohibited Claim:** Do **NOT** describe this method as *"noise-aware training"* (circuit gradients are computed without shot/Kraus noise during training).
2. **Offline Bell-State Probe Audit vs. True-`p` Controller Input:**
   - Currently, `run_bell_state_noise_probe` (`src/adaptive_circuits/noise_aware_drq.py`) is executed **separately** to audit noise estimation bias & channel non-identifiability (proving single-basis $ZZ$ parity is blind to pure phase damping), whereas the controller policies receive the true injected simulator noise probability `p` directly.
   - **Prohibited Claim:** Do **NOT** claim *"online calibration-driven architecture selection"* in current results.
3. **Optional Implementation Plan — Estimated-Noise-Driven Selection (Pending User Approval):**
   - *Step 1:* Run shot-based Bell $ZZ$ probe ($N_{\text{shots}}=1024$) per environment condition to obtain $\hat{p}_{\mathrm{eff}}$ (with optional multi-basis $XX, YY, ZZ$ upgrade for depolarizing/dephasing separation).
   - *Step 2:* Feed $\hat{p}_{\mathrm{eff}}$ into `NoiseAwareController.select_architecture` and compare oracle-$p$ vs $\hat{p}_{\mathrm{eff}}$ selection mismatch and Macro F1 sensitivity in a dedicated ablation table (requires authorization; NOT executed in Phase 13B).

---

## 2. Corrected Non-Redundant Controller Policy Taxonomy (Task 5)

Previously (`v3.0`), `resource_unaware` and `per_noise_val_tuned` executed the identical code branch inside `NoiseAwareController.select_architecture` (both set $\lambda_g=\lambda_d=\lambda_r=0$ inside `ResourceBudget`). Phase 13B (`v3.1`) replaces them with genuinely distinct comparators:

| Policy ID | Information Available | Hard `ResourceBudget` Enforced? | Candidate Library Trained | Selection Criterion |
|---|---|---|---:|---|
| **`FixedDRQ_L1`..`L6`** | Static choice ($L \in \{1,2,4,6\}$, `linear`) | No (baseline reference) | 1 model | Fixed depth; zero architecture search |
| **`global_best_fixed`** | Mean val loss across full noise grid | Yes (Feasible pool) | 12 models | Single fixed $(L, E)$ minimizing mean $L_{\mathrm{val}}(p)$ over all $p$ |
| **`noise_unaware`** | Noiseless `L_val(0)` + resources only | Yes (`max_depth=35`, etc.) | 12 models | Minimize $L_{\mathrm{val}}(0) + \lambda_g G_{\mathrm{norm}} + \lambda_d D_{\mathrm{norm}}$ at $p=0$, frozen for all $p$ |
| **`rule_based`** | Effective noise $p$ only (no pool val loss) | Yes (within feasible pool) | 1 heuristic choice | `get_noise_adaptive_depth(p)`, `get_noise_adaptive_entanglement(p)` |
| **`budget_constrained_val`** | Noisy `L_val(p)` at each $p$ | Yes (rejects e.g. 4q `L6_circular` depth=42) | 12 models (`11` feasible on 4q) | Minimize $L_{\mathrm{val}}(p)$ inside `ResourceBudget` ($\lambda=0$) |
| **`unconstrained_val_tuned`** | Noisy `L_val(p)` at each $p$ | **No** (evaluates full 12-cand pool) | 12 models | Minimize $L_{\mathrm{val}}(p)$ ignoring depth/CNOT/param caps ($\lambda=0$) |
| **`objective_adaptive`** *(Proposed)* | `L_val(0)`, noisy `L_val(p)`, resources, noise $p$ | Yes (`max_qubits=4, max_depth=35, max_cnot=24, max_total=100, max_params=80`) | 12 models | Minimize $L_{\mathrm{val}}(p) + \lambda_g G_{\mathrm{norm}} + \lambda_d D_{\mathrm{norm}} + \lambda_r L_{\mathrm{robust}}$ |

---

## 3. Classical Baselines, Parameter Counts & Hyperparameter Budgets (Task 6)

### 3.1 Renaming `ParameterMatchedNN` -> `CompactMLP`
`MLPClassifier(hidden_layer_sizes=(6,))` in Scikit-Learn uses 1 output neuron for binary classification (`y in {0, 1}`). Exact trainable weights + biases equal:
$$P_{\mathrm{MLP}}(d_{\mathrm{in}}, h=6, n_{\mathrm{out}}=1) = (d_{\mathrm{in}} \cdot 6 + 6) + (6 \cdot 1 + 1) = 6(d_{\mathrm{in}} + 2) + 1.$$
- **`breast_cancer` (`Full_Features`, $d_{\mathrm{in}}=30$):** **$193$** trainable parameters (vs 17–77 for QNNs — **not** parameter-matched!).
- **`breast_cancer` (`Reduced_Features`, $d_{\mathrm{in}}=4$):** **$37$** trainable parameters (sits between 4q `L2` (`29`) and `L4` (`53`), **not** strictly matched per depth).
- **`moons` / `circles` ($d_{\mathrm{in}}=2$):** **$25$** trainable parameters (sits between 2q `L2` (`15`) and `L4` (`27`)).

Accordingly, `ParameterMatchedNN` is renamed **`CompactMLP`** (`src/classical_models/mlp.py::build_compact_mlp`, `count_mlp_trainable_params`), verified in `tests/test_resource_accounting_canonical.py`, and never mislabeled as globally parameter-matched.

### 3.2 Complete Classical Comparator Suite & Train-Only Tuning Budgets
Zero hyperparameters are tuned on validation or held-out test partitions:

| Model | Trainable Parameters ($d=30$ / $d=4$ / $d=2$) | Hyperparameter / Search Budget (Train Split Only) |
|---|---|---|
| **`DummyMajority`** | `0` | Most-frequent class floor (`strategy="most_frequent"`) |
| **`LogisticRegression`** | `31` / `5` / `3` | Default L2 regularization (`C=1.0, max_iter=500`), zero CV tuning |
| **`CompactMLP`** *(renamed)* | **`193` / `37` / `25`** | Fixed single hidden layer `(6,)`, `max_iter=400`, ReLU + Adam |
| **`StandardMLP`** | `1025` / `193` / `129` | Fixed single hidden layer `(32,)`, `max_iter=400`, ReLU + Adam |
| **`RandomForest`** | Non-parametric (`100` trees, `max_depth=5`) | Fixed ensemble budget (`n_estimators=100, max_depth=5`) |
| **`SVM_RBF`** | Support vectors (kernel) | Default RBF kernel (`gamma='scale', C=1.0, probability=True`) |
| **`Tuned_RFF`** *(Classical Fourier Comparator)* | **`51`** linear weights (`n_components=50 + 1` bias) | `src/classical_models/rff_baseline.py::tune_rff`: `RBFSampler(n_components=50)` + `LogisticRegression`, **20 Optuna TPE trials** optimizing **5-fold StratifiedKFold CV accuracy strictly on `X_train`** (`gamma in [1e-3, 10.0]` log-uniform, `C in [1e-2, 1000.0]` log-uniform) |
