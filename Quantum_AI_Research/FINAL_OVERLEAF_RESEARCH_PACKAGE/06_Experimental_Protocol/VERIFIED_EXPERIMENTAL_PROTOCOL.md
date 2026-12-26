# Verified Experimental Protocol (`3.1-phase13d-frozen` + Phase 13E Audit Disclosures)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Principal Investigator:** Tangella Nagaraju  
**Machine-Readable Config:** [configs/revised_protocol_v3_1.yaml](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/configs/revised_protocol_v3_1.yaml)  
**Freeze Manifest:** [FINAL_MODEL_MANIFEST.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_MODEL_MANIFEST.json) (`360/360` checkpoints, `test_split_access = LOCKED_UNTIL_USER_APPROVAL`)

---

## 1. Benchmark Datasets & Split Governance (`src/datasets/dataset_loader.py`)

| Dataset | Generation / Source | Total $N$ | Raw Features $d$ | Qubits $n_q$ | Train / Val / Test (`60/20/20`) | Independence & Exposure Status |
|---|---|---:|---:|---:|---|---|
| `breast_cancer` | `sklearn.datasets.load_breast_cancer` | `569` | `30` (`PCA -> 4`) | `4` | `341 / 114 / 114` | **Fixed-corpus repeated-holdout dependent** + Phase 4 (`seed=42`) touched `114` observations that reappear across all 10 `v3_1` seeds (`DATASET_SPLIT_OVERLAP_MATRIX.csv`). |
| `moons` | `make_moons(n=200, noise=0.15, random_state=seed)` | `200` | `2` | `2` | `120 / 40 / 40` | **Independent per-seed synthetic realizations** (`0/200` Phase 4 overlap across all 10 seeds). |
| `circles` | `make_circles(n=200, noise=0.10, factor=0.5, random_state=seed)` | `200` | `2` | `2` | `120 / 40 / 40` | **Independent per-seed synthetic realizations** (`0/200` on `9/10` seeds; `1` point at `seed=42`). |

**Leakage-Free Preprocessing Order:** `StandardScaler -> PCA(n_components=4, random_state=42) [only BC Reduced] -> MinMaxScaler((0, pi))`, fitted exclusively on `X_train` before transforming `X_val` (and frozen for later `X_test`).

**Canonical Seed Set (`n=10`):** `[42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512]`.

---

## 2. Candidate Quantum Architecture Space & Training Regime

- **Structured Search Grid (`12` architectures):** $L \in \{1, 2, 4, 6\}$ data re-uploading blocks $\times$ entanglement $E \in \{\text{none}, \text{linear}, \text{circular}\}$.
- **Circuit Training (`default.qubit` pure-state backprop):** Noiseless Adam optimization (`lr=0.06`, `batch_size=16`, max `25` epochs, early-stopping patience `8`, `logit_scale=3.0`) minimizing `logaddexp(0, -y_pm * eta(x))` (`y_pm in {-1, +1}`).
- **Canonical Resource Accounting (`v2.0-canonical-dag`) & Hard Budget:** `max_qubits=4`, `max_circuit_depth=35` (ASAP DAG), `max_cnot_gates=24`, `max_total_gates=100`, `max_trainable_parameters=80`. This enforces `11` feasible candidates on `breast_cancer` (excluding 4q `L6_circular` at DAG depth `42 > 35`) and `12` on `moons`/`circles`.

---

## 3. Noise Simulation, Bell Probe, & Policy Comparators

- **Depolarizing Sweep (Primary Validation & Policy Grid):** `p in {0.000, 0.001, 0.005, 0.010, 0.020, 0.050}` evaluated via Kraus channels on `default.mixed` (`2,160` candidate rows).
- **Extra Noise Channels (Multi-Channel Generalization):** `amplitude_damping`, `phase_damping`, `bit_flip` at `p in {0.005, 0.020, 0.050}` (`1,890` policy rows).
- **Bell-State Probe Grid:** `72` runs (`4` channels $\times$ `6` noise rates $\times$ `3` shot/exact regimes) measuring $\langle Z_0 Z_1\rangle$ parity -> scalar $\hat{p}_{\mathrm{eff}}$.
- **Selection Objective (`objective_adaptive`):** Minimizes $J(a; \rho_p) = L_{\mathrm{val}}(a; \rho_p) + 0.15 G_{\mathrm{norm}}(a) + 0.10 D_{\mathrm{norm}}(a) + 0.20 L_{\mathrm{robust}}(a; \rho_p)$ over $\mathcal{A}_{\mathrm{feas}}$.
  - **Phase 13E Audit Rule:** `estimated_noise_adaptive` (`p_eff = p_est`) produced `450/450` identical selections to `objective_adaptive` because $J$ uses empirical `L_val(a; rho_p)` rather than `p_eff`, so it must be collapsed out of independent comparative tables; Bell estimation actively drives `estimated_rule_based` vs `rule_based`.
- **Penalty & Constraint Ablations (`1,260` rows):** `full_objective_adaptive`, `ablation_no_gate_penalty`, `ablation_no_depth_penalty`, `ablation_no_robustness_penalty`, `ablation_no_resource_penalties`, `ablation_noise_unaware`, `ablation_unconstrained_budget`.
- **Classical Comparators (`420` rows across Full & Reduced features):** `DummyMajority`, `LogisticRegression` (default L2), `SVM_RBF` (frozen `v3_1`: default `SVC(kernel="rbf")`), `RandomForest` (`100` trees, `max_depth=5`), `CompactMLP` (`hidden=(6,)`: `193/37/25` params), `StandardMLP` (`hidden=(32,)`: `1025/193/129` params), and `Tuned_RFF` (`50` RFF + `LogisticRegression` = `51` params, `20` Optuna trials x `5`-fold CV inside outer-scaled `X_train`).
- **Hardware-Inspired Aer Evaluation (`30` rows):** All `10` BC validation splits (`114` samples) across `FixedDRQ_L2`, `FixedDRQ_L4`, `objective_adaptive` (`p=0.050`) compiled to linear 4q coupling map with `T1=50us, T2=70us, p_1q=0.0005, p_cx=0.010, shots=1024`. Explicitly **NOT** physical QPU execution.

---

## 4. Statistical & Pre-Test Lock Rules

- **Primary Metric:** `val_macro_f1` (secondary: `balanced_accuracy`, `accuracy`, `mcc`, `roc_auc`, `val_loss`, `cnot_gates`, `circuit_depth`).
- **No Pooling Across Noise Rates:** Paired comparisons (`n=10` seeds per `(dataset, noise_rate)`) compute exact two-sided Wilcoxon signed-rank `p`, `2,000`-resample paired bootstrap `95%` CIs (`seed=42`), Cohen's $d_z$, rank-biserial $r$, and Holm–Bonferroni + BH-FDR multiplicity corrections across the `6` noise strata.
- **Test Unlock Gate:** `X_test, y_test` remain untouched until PI resolves Option 1 vs Option 2 in [UPDATED_FINAL_TEST_READINESS_REPORT.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/UPDATED_FINAL_TEST_READINESS_REPORT.md).
