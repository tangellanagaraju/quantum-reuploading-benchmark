# Protocol v3.2 Experimental Results Report (`V3_2_EXPERIMENTAL_RESULTS_REPORT.md`)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-03  
**Scope:** **Validation Splits Only across All 4 Benchmarks (`X_test, y_test` STRICTLY LOCKED)**

---

## 1. Stage A — Fold-Local `Pipeline` Classical Baselines Across All 4 Datasets (`n = 10` Seeds)

Source: [v3_2_classical_summary.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/statistics/v3_2_classical_summary.csv) and [tab04_v3_2_classical_baselines.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/tables/tab04_v3_2_classical_baselines.csv). Every tuned baseline (`LogisticRegression`, `SVM_RBF`, `Tuned_RFF`, `RandomForest`) used identical **`20 Optuna trials x 5-fold inner Pipeline CV`** inside each seed's training split with zero outer preprocessing leakage.

| Dataset | Feature Space | Top Classical Model | Mean Val Macro F1 ± SD | Tuned `SVM_RBF` F1 | Tuned `Tuned_RFF` F1 | `StandardMLP` F1 | `CompactMLP` F1 | `DummyMajority` F1 |
|---|---|---|---|---|---|---|---|---|
| **Banknote Authentication** (Untouched Real, `4` features) | Reduced (`4D`, exact) | **`SVM_RBF`** | **`0.9981 ± 0.0026`** | **`0.9981 ± 0.0026`** | `0.9970 ± 0.0024` | `0.9813 ± 0.0092` | `0.9202 ± 0.0251` | `0.3541 ± 0.0000` |
| **Breast Cancer** (Exploratory Historical) | `Full_Features` (`30D`) | **`SVM_RBF`** | **`0.9678 ± 0.0111`** | **`0.9678 ± 0.0111`** | `0.9630 ± 0.0159` | `0.9522 ± 0.0173` | `0.8717 ± 0.1721` | `0.3858 ± 0.0017` |
| **Breast Cancer** (Exploratory Historical) | `Reduced_Features` (`PCA-4`) | **`Tuned_RFF`** | **`0.9621 ± 0.0174`** | `0.9564 ± 0.0223` | **`0.9621 ± 0.0174`** | `0.9522 ± 0.0187` | `0.8945 ± 0.0557` | `0.3858 ± 0.0017` |
| **Two Moons** (Confirmatory Synthetic) | Reduced (`2D`) | **`SVM_RBF`** | **`0.9850 ± 0.0243`** | **`0.9850 ± 0.0243`** | `0.9724 ± 0.0220` | `0.8797 ± 0.0350` | `0.8745 ± 0.0515` | `0.3333 ± 0.0000` |
| **Concentric Circles** (Confirmatory Synthetic) | Reduced (`2D`) | **`Tuned_RFF`** | **`0.9850 ± 0.0211`** | `0.9825 ± 0.0206` | **`0.9850 ± 0.0211`** | `0.7561 ± 0.0698` | `0.6160 ± 0.1542` | `0.3333 ± 0.0000` |

**Key Takeaways:**
1. On **Banknote Authentication**, fold-local tuned `SVM_RBF` (`0.9981`), `Tuned_RFF` (`0.9970`), `LogisticRegression` (`0.9937`), and `RandomForest` (`0.9933`) all match or outperform the best 4-qubit fixed quantum model (`FixedDRQ_L6: 0.9948` clean; `FixedDRQ_L4: 0.9944`) while training in `3.80–4.19s` (`SVM_RBF`/`Tuned_RFF`/`LogisticRegression`) vs `2,355.00s` clean 12-circuit quantum library search.
2. On **`Two Moons`** (`0.9850` `SVM_RBF` vs `0.9850` `FixedDRQ_L4` at `p=0`) and **`Concentric Circles`** (`0.9850` `Tuned_RFF` / `0.9825` `SVM_RBF`), tuned classical kernel/RFF baselines remain fully competitive with or superior to noiseless/noisy DRQ models, confirming no quantum accuracy advantage is claimed.

---

## 2. Stages B & C — Quantum Policy Validation Results (`banknote_authentication` + Preserved `v3_1`)

Source: [v3_2_descriptive_stats.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/statistics/v3_2_descriptive_stats.csv) and [tab06_v3_2_proposed_vs_baselines.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/tables/tab06_v3_2_proposed_vs_baselines.csv). Primary policy comparison excludes duplicate `estimated_noise_adaptive` (`estimated_rule_based` reported separately under multi-channel Bell-probe experiments).

### 2.1 New Untouched Real-World Benchmark: `banknote_authentication` (`4` Qubits, `n=10`, `270` Val Samples)

| Depolarizing `p` | `FixedDRQ_L4` F1 (`12` CX) | `FixedDRQ_L6` F1 (`18` CX) | `NonEntanglingDRQ_Best` (`0` CX) | `objective_adaptive` F1 (Mean CX) | `rule_based` F1 (Mean CX) | `budget_constrained_val` F1 (Mean CX) |
|---|---|---|---|---|---|---|
| `0.000` | `0.9944` (`12.0`) | `0.9948` (`18.0`) | `0.9146` (`0.0`) | `0.9884` (`8.4`) | `0.9944` (`12.0`) | `0.9948` (`15.6`) |
| `0.001` | `0.9944` (`12.0`) | `0.9948` (`18.0`) | `0.9154` (`0.0`) | `0.9754` (`6.0`) | `0.9944` (`12.0`) | `0.9948` (`14.4`) |
| `0.005` | `0.9944` (`12.0`) | `0.9948` (`18.0`) | `0.9206` (`0.0`) | `0.9694` (`4.8`) | `0.9813` (`6.0`) | `0.9948` (`13.8`) |
| `0.010` | `0.9940` (`12.0`) | `0.9951` (`18.0`) | `0.9205` (`0.0`) | **`0.9094` (`0.0`)** | `0.9810` (`6.0`) | `0.9937` (`11.4`) |
| `0.020` | `0.9933` (`12.0`) | `0.9955` (`18.0`) | `0.9083` (`0.0`) | **`0.9109` (`0.0`)** | `0.9109` (`0.0`) | `0.9937` (`11.4`) |
| `0.050` | **`0.9746`** (`12.0`) | `0.8793` (`18.0`) | `0.9151` (`0.0`) | **`0.9151` (`0.0`)** | **`0.8395`** (`0.0`) | `0.9151` (`0.0`) |

### 2.2 Critical Cross-Benchmark Scientific Findings (Including Negative Results)

1. **Entanglement Necessity vs. Premature Over-Pruning (`Banknote` & `Two Moons` Negative Findings):**
   - Unlike **Concentric Circles** (`NonEntanglingDRQ_Best = 0.9875–0.9950`) and **Breast Cancer** (`0.9145–0.9202`, within `-0.0083` of `FixedDRQ_L4` at `p=0.05`), **Banknote Authentication strongly depends on CNOT entanglement** (`NonEntanglingDRQ_Best = 0.9083–0.9206` vs `FixedDRQ_L4 = 0.9746–0.9944`, an `~0.080` Macro F1 gap at low/moderate noise).
   - Consequently, fixed multi-objective penalty weights (`lambda_g=0.15, lambda_d=0.10, lambda_r=0.20`) cause **`objective_adaptive` to over-prune CNOTs prematurely on Banknote** as low as `p=0.010` and `p=0.020` (`0.9094` vs `0.9940`, `-0.0846`, and `0.9109` vs `0.9933`, `-0.0824`), just as it over-pruned `Two Moons` at `p=0.050` (`0.9172` vs `0.9825`, `-0.0653`).
   - Meanwhile, on Banknote at `p=0.010` and `p=0.020`, `budget_constrained_val` (zero complexity penalty, `tab09_v3_2_ablations.csv` `ablation_no_resource_penalties`) keeps entangling depth (`11.4` CNOTs) and achieves **`0.9937`**. Wait — at `p=0.050` even `ablation_no_resource_penalties` drops to `0.9151` (`0` CNOTs) because noisy validation log-loss favors shallower circuits despite higher F1 of `FixedDRQ_L4` (`0.9746` vs loss `0.4182` > `L2_none` `0.3020`), whereas `noise_unaware` keeps clean-selected entangling circuits (`8.4` CNOTs) at `0.9835`!
2. **Heuristic Depth Contraction vs. Objective Selection at High Noise (`p=0.050`):**
   - At `p=0.050`, `objective_adaptive` selects `L2_none` (`depth = 6.0`, `0` CNOTs) on Banknote and outperforms heuristic `rule_based` (`L1_none`, `depth = 3.0`) by **`+0.0756` Macro F1 (`0.9151` vs `0.8395`)**, mirroring its `+0.1002` advantage over `rule_based` on `Two Moons` (`0.9172` vs `0.8170`) and `+0.0316` advantage on `Breast Cancer` (`0.9126` vs `0.8810`).

---

## 3. Stage C Extra Noise Channels & Stage D Hardware-Inspired Aer Simulation

1. **Multi-Channel Bell-Probe Validation (`tab07_v3_2_noise_channels.csv`):**
   - Across `banknote_authentication` (`n=10`), `bit_flip` at `p=0.020/0.050` collapses `objective_adaptive` (`0.9116 / 0.9151`, `0` CNOTs) and degrades `estimated_rule_based` (`0.8660 / 0.8391`) while `FixedDRQ_L4` retains `0.9937 / 0.9777`.
   - Under `phase_damping` at `p=0.020/0.050`, `FixedDRQ_L4` remains almost immune (`0.9940 / 0.9940`). `estimated_rule_based` matches `FixedDRQ_L4` (`0.9940`) purely because the **ZZ Bell-state probe is 100% blind to pure dephasing** (`p_est = 0.0`, selecting `L4_linear`), re-confirming the channel non-identifiability finding (`CLM-06`).
2. **Hardware-Inspired Qiskit Aer Simulation (`tab12_v3_2_hardware_inspired.csv`):** *(Assumed transmon parameters; NOT physical IBM QPU)*
   - **Banknote Authentication (`n=10`, `270` val samples):**
     - `FixedDRQ_L4` (`transpiled_depth = 40.3`, `transpiled_cx = 12.0`): `ideal_aer_f1 = 0.9937`, `hw_inspired_f1 = 0.9929 ± 0.0045` (`retention = 0.9992`), `state_fidelity = 0.7959 ± 0.0032`.
     - `FixedDRQ_L2` (`transpiled_depth = 25.0`, `transpiled_cx = 6.0`): `ideal_aer_f1 = 0.9798`, `hw_inspired_f1 = 0.9787 ± 0.0114` (`retention = 0.9989`), `state_fidelity = 0.8910 ± 0.0018`.
     - `ObjectiveAdaptive` (`transpiled_depth = 6.0`, `transpiled_cx = 0.0`): `ideal_aer_f1 = 0.9106`, `hw_inspired_f1 = 0.9105 ± 0.0103` (`retention = 1.0000`), **`state_fidelity = 0.9907 ± 0.0003`**.
   - **Contrast (`Banknote` vs `Breast Cancer`):** On both 4-qubit tasks, CNOT removal raises density-matrix state fidelity from `0.7959–0.8048` to `0.9907–0.9911`, but on `Banknote` that state-fidelity gain comes at an **`~0.0824`** classification Macro F1 cost (`0.9105` vs `0.9929`), proving **hardware fidelity preservation does not automatically translate into task-level classification robustness when entanglement carries discriminative decision capacity**.
