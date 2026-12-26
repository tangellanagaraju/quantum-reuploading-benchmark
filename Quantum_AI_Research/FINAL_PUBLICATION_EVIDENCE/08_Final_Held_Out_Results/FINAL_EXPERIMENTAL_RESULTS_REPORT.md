# Final Stage E Experimental Results Report (`FINAL_EXPERIMENTAL_RESULTS_REPORT.md`)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-03  
**Scope:** **One-Time Held-Out Test Evaluation Across All 4 Benchmarks (`875,660` Prediction Records Verified)**

---

## 1. Classical Pipeline Baselines on Held-Out Test Splits (`n = 10` Seeds)

Source: [stage_e_classical_summary.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/statistics/stage_e_classical_summary.csv) and [tab04_final_classical_baselines.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/tables/tab04_final_classical_baselines.csv). Every model used Stage A's frozen fold-local `Pipeline` hyperparameters (`max_val_match_delta = 0.000e+00`).

| Dataset & Regime | Feature Space | Top Classical Model | Test Macro F1 ± SD | `SVM_RBF` F1 | `Tuned_RFF` F1 | `RandomForest` F1 | `StandardMLP` F1 | `CompactMLP` F1 |
|---|---|---|---|---|---|---|---|---|
| **Banknote Authentication** *(Untouched Real)* | `Reduced_Features` (`4D`) | **`SVM_RBF`** | **`0.9981 ± 0.0032`** | **`0.9981 ± 0.0032`** | `0.9978 ± 0.0026` | `0.9903 ± 0.0040` | `0.9783 ± 0.0118` | `0.9088 ± 0.0279` |
| **Breast Cancer** *(Exploratory Historical)* | `Full_Features` (`30D`) | **`SVM_RBF`** | **`0.9746 ± 0.0064`** | **`0.9746 ± 0.0064`** | `0.9669 ± 0.0180` | `0.9513 ± 0.0163` | `0.9534 ± 0.0200` | `0.8679 ± 0.1718` |
| **Breast Cancer** *(Exploratory Historical)* | `Reduced_Features` (`PCA-4`) | **`StandardMLP`** | **`0.9593 ± 0.0127`** | `0.9537 ± 0.0217` | `0.9558 ± 0.0193` | `0.9511 ± 0.0165` | **`0.9593 ± 0.0127`** | `0.9102 ± 0.0449` |
| **Two Moons** *(Confirmatory Synthetic)* | `Reduced_Features` (`2D`) | **`Tuned_RFF`** | **`0.9825 ± 0.0206`** | `0.9638 ± 0.0726` | **`0.9825 ± 0.0206`** | `0.9750 ± 0.0236` | `0.8623 ± 0.0557` | `0.8279 ± 0.0746` |
| **Concentric Circles** *(Confirmatory Synthetic)* | `Reduced_Features` (`2D`) | **`SVM_RBF`** | **`0.9850 ± 0.0175`** | **`0.9850 ± 0.0175`** | `0.9800 ± 0.0198` | `0.9750 ± 0.0204` | `0.7538 ± 0.0698` | `0.5824 ± 0.1357` |

**Finding:** Held-out classical baselines (`SVM_RBF`, `Tuned_RFF`, `RandomForest`, `LogisticRegression`, `StandardMLP`) equal or outperform all compact quantum models across every benchmark, confirming zero quantum accuracy advantage. Note compact QNNs do consistently outperform same-scale `CompactMLP` (`0.9850` vs `0.8279` on clean Moons; `0.9825` vs `0.5824` on clean Circles; `0.9813` vs `0.9088` on clean Banknote), though `Tuned_RFF` (`51` params) beats `objective_adaptive` cleanly on Banknote (`0.9978` vs `0.9813`).

---

## 2. Primary Quantum Policies & Validation-vs-Test Replication (`FINAL_HELD_OUT_TEST_RESULTS.csv`)

Across all `4` datasets, every held-out test trajectory closely tracks Protocol `v3.2` validation findings ([stage_e_val_vs_test_comparison.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/statistics/stage_e_val_vs_test_comparison.csv)):

| Dataset & Noise `p` | `FixedDRQ_L4` Test F1 (`CX`) | `NonEntangling_Best` (`0` CX) | Primary `objective_adaptive` F1 (`CX`) | `rule_based` F1 (`CX`) | `noise_unaware` F1 (`CX`) | Secondary `budget_constrained_val` (`[sec]`) |
|---|---|---|---|---|---|---|
| **Banknote** `p=0.000` | `0.9903` (`12.0`) | `0.9094` (`0.0`) | `0.9813` (`8.4`) | `0.9903` (`12.0`) | `0.9813` (`8.4`) | `0.9925` (`15.6`) |
| **Banknote** `p=0.010` | `0.9899` (`12.0`) | `0.9162` (`0.0`) | **`0.9074` (`0.0`)** | `0.9750` (`6.0`) | `0.9809` (`8.4`) | `0.9888` (`11.4`) |
| **Banknote** `p=0.020` | `0.9892` (`12.0`) | `0.9041` (`0.0`) | **`0.9067` (`0.0`)** | `0.9067` (`0.0`) | `0.9813` (`8.4`) | `0.9884` (`11.4`) |
| **Banknote** `p=0.050` | **`0.9747` (`12.0`)** | `0.9110` (`0.0`) | **`0.9110` (`0.0`)** | **`0.8385` (`0.0`)** | `0.9790` (`8.4`) | `0.9110` (`0.0`) |
| **Moons** `p=0.000` | `0.9775` (`4.0`) | `0.9449` (`0.0`) | `0.9850` (`3.4`) | `0.9775` (`4.0`) | `0.9850` (`3.4`) | `0.9850` (`8.0`) |
| **Moons** `p=0.050` | **`0.9775` (`4.0`)** | `0.9198` (`0.0`) | **`0.9023` (`0.0`)** | **`0.7861` (`0.0`)** | `0.9850` (`3.4`) | `0.9324` (`1.2`) |
| **Circles** `p=0.000` | `0.9775` (`4.0`) | `0.9825` (`0.0`) | `0.9825` (`4.8`) | `0.9775` (`4.0`) | `0.9825` (`4.8`) | `0.9775` (`8.2`) |
| **Circles** `p=0.050` | `0.9700` (`4.0`) | `0.9775` (`0.0`) | **`0.9750` (`0.0`)** | `0.9388` (`0.0`) | `0.9750` (`4.8`) | `0.9699` (`1.0`) |
| **Breast Cancer** `p=0.000` | `0.9260` (`12.0`) | `0.9177` (`0.0`) | `0.9183` (`1.2`) | `0.9260` (`12.0`) | `0.9183` (`1.2`) | `0.9280` (`15.6`) |
| **Breast Cancer** `p=0.050` | `0.9083` (`12.0`) | `0.9191` (`0.0`) | **`0.9139` (`0.0`)** | `0.8627` (`0.0`) | `0.9163` (`1.2`) | `0.9191` (`0.0`) |

---

## 3. Multi-Channel, Ablation, and Hardware-Inspired Aer Held-Out Results

1. **Confirmation of Banknote & Moons Negative Over-Pruning:** Held-out test evaluation confirms **every single validation negative finding**:
   - Fixed penalty weights (`0.15, 0.10, 0.20`) cause `objective_adaptive` to drop `-0.0825` F1 on Banknote at `p=0.010/0.020` and `-0.0752` on Moons at `p=0.050` when removing essential CNOTs. Conversely, on non-entangling-sufficient **Circles** (`+0.0050`, `0` CX) and **exploratory Breast Cancer** (`+0.0055`, `0` CX), zero-CNOT selection saves `100%` of two-qubit gates with slightly higher held-out F1 than `FixedDRQ_L4`.
   - At severe depolarizing noise (`p=0.050`), `objective_adaptive` substantially outperforms heuristic `rule_based` on held-out test across Banknote (`0.9110` vs `0.8385`), Moons (`0.9023` vs `0.7861`), Circles (`0.9750` vs `0.9388`), and Breast Cancer (`0.9139` vs `0.8627`).
2. **Extra Channels (`tab07_final_noise_channels_test.csv`):** Under `amplitude_damping` on Banknote at `p=0.050`, `FixedDRQ_L4` holds `0.9840` while `objective_adaptive` (`0` CX) drops to `0.8976`; secondary `budget_constrained_val` holds `0.9880` (`p=0.02`) and `0.9318` (`p=0.05`). Under `phase_damping` across all datasets, `estimated_rule_based` still exhibits ZZ Bell-probe blindness (`p_est=0.0`).
3. **Hardware-Inspired Qiskit Aer Held-Out Test Simulation (`tab12_final_hardware_inspired_test.csv`):** *(Assumed transmon parameters; **NOT** live physical QPU)*
   - **Banknote (`270` test samples $\times$ `10` seeds):** `FixedDRQ_L4` (`transpiled_depth=39.6, CX=12.0`: `hw_f1=0.9895 ± 0.0068, fidelity=0.7955 ± 0.0029`); `FixedDRQ_L2` (`hw_f1=0.9757 ± 0.0161, fidelity=0.8925`); `ObjectiveAdaptive` (`depth=6.0, CX=0.0`: `hw_f1=0.9052 ± 0.0219, fidelity=0.9908 ± 0.0004`).
   - **Breast Cancer (`114` test samples $\times$ `10` seeds):** `FixedDRQ_L4` (`depth=40.0, CX=12.0`: `hw_f1=0.9240 ± 0.0288, fidelity=0.8033`); `FixedDRQ_L2` (`hw_f1=0.9174, fidelity=0.9009`); `ObjectiveAdaptive` (`depth=6.0, CX=0.0`: `hw_f1=0.9130 ± 0.0347, fidelity=0.9910 ± 0.0003`).
4. **Offline Overhead vs. Deployment Inference Latency (`tab11_final_computational_overhead.csv`):** Clean active-CPU library search requires median `2,355.00s` (Banknote `n=7`) and `908.19s` (BC `n=4`) offline, reducing held-out test deployment inference latency from `5.40s -> 0.87s` (`6.2x` speedup on Banknote) and `2.12s -> 0.34s` (`6.3x` on BC).
