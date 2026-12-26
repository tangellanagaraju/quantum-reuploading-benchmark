# FINAL NUMERICAL EVIDENCE (`FINAL_NUMERICAL_EVIDENCE.md`)

**Project:** *Resource-Constrained Architecture Selection for Quantum Data Re-Uploading Classifiers: A Noise-Robustness Benchmarking Study*  
**Protocol Version:** Frozen Protocol `v3.2` — Stage E Held-Out Evaluation (`test_split_accessed = true`)  
**Verification Basis:** Recomputed directly from [results_stage_e/tables/](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/tables/), [FINAL_HELD_OUT_TEST_RESULTS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_HELD_OUT_TEST_RESULTS.csv), [FINAL_CLASSICAL_BASELINE_RESULTS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_CLASSICAL_BASELINE_RESULTS.csv), [results_stage_e/stage_e_independent_metric_verification.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/stage_e_independent_metric_verification.csv), and [results_v3_2/tables/](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_2/tables/). Zero extrapolated or unprinted values.

---

## 1. Execution Scale & Verification Parity (`Stage E`)

- **Total Held-Out Prediction Rows:** `875,660` ([FINAL_TEST_PREDICTIONS.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/FINAL_TEST_PREDICTIONS.csv))
- **Evaluated Rows:** `350` Stage A classical `Pipeline` test runs + `7,200` quantum candidate test evaluations (`480` frozen checkpoints across `6` depolarizing + `9` extra noise settings) + `2,640` policy runs + `2,160` extra-channel runs + `1,680` ablation runs + `60` Qiskit Aer hardware-inspired simulations.
- **Stage A Validation Reproduction Drift:** `max_delta = 0.0` ([stage_e_execution_metadata.json](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/logs/stage_e_execution_metadata.json)).
- **Independent Metric Recomputation Discrepancy:** `max_abs_discrepancy = 0.000e+00` across `7,200` quantum + `350` classical evaluations ([stage_e_independent_metric_verification.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/stage_e_independent_metric_verification.csv)).
- **Independent Statistical Audit Discrepancy:** `max_delta = 0.000e+00` across `168` rows ([stage_e_statistical_analysis.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/statistics/stage_e_statistical_analysis.csv)).

---

## 2. Benchmark Datasets & Candidate Architecture Space (`Tab01`, `Tab03`)

| Dataset | Source & License | Raw -> Dedup Rows | Features -> Qubits | Split (`60/20/20`) | Statistical Regime | Historical Exposure |
|---|---|---:|---:|---|---|---|
| `banknote_authentication` | UCI ID 267 (CC BY 4.0) | `1,372` -> `1,348` | `4` -> `4` (no PCA) | `808 / 270 / 270` | `untouched_fixed_corpus_repeated_holdout` | Zero historical exposure |
| `moons` | `make_moons(200, noise=0.15)` | `200` -> `200` | `2` -> `2` | `120 / 40 / 40` | `confirmatory_independent_synthetic` | Zero (`0/60` Phase 4 test overlap) |
| `circles` | `make_circles(200, noise=0.10, factor=0.5)` | `200` -> `200` | `2` -> `2` | `120 / 40 / 40` | `confirmatory_independent_synthetic` | Zero test overlap (`0/60`; 1 incidental train coord.) |
| `breast_cancer` | `load_breast_cancer` (CC BY 4.0) | `569` -> `569` | `30` -> `4` (train PCA) | `341 / 114 / 114` | `exploratory_historical_fixed_corpus` | `seed=42`: `50/114` (`43.86%`) test overlap; other 9 seeds: `13–25/114` (`11.40%–21.93%`) |

### Canonical Resource Profiles (`4` Qubits, Budget: $n_q \le 4, D \le 35, G_{2\text{Q}} \le 24, G_{\text{tot}} \le 100, P \le 80$)

- **Non-Entangling (`none`):** $G_{2\text{Q}}=0$, $D=3L$ (`L=1,2,4,6 -> D=3, 6, 12, 18`; params `17, 29, 53, 77`). All feasible.
- **Linear (`linear`):** $G_{2\text{Q}}=3L$ (`3, 6, 12, 18`), $D=1+5L$ (`6, 11, 21, 31`; total gates `15, 30, 60, 90`; params `17, 29, 53, 77`). All feasible.
- **Circular (`circular`):** $G_{2\text{Q}}=4L$ (`4, 8, 16, 24`), $D=7L$ (`7, 14, 28, 42`; total gates `16, 32, 64, 96`). **`L6_circular` ($D=42 > 35$) is excluded** (`11/12` feasible for `4` qubits; `12/12` feasible for `2` qubits where $D_{\max}=30$).

---

## 3. Held-Out Classical Baselines (`Tab04`, `10` Seeds, Fold-Local `Pipeline`)

| Dataset | Feature Space | Model | Trainable Params | Val F1 (Mean) | Test F1 Mean ± Std | Test Bal. Acc Mean | Test ROC-AUC Mean | Test Loss Mean |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `banknote_authentication` | `Reduced_Features` (4) | `SVM_RBF` | `-1` (kernel) | `0.9981` | **`0.9981 ± 0.0032`** | `0.9983` | `1.0000` | `0.0062` |
| `banknote_authentication` | `Reduced_Features` (4) | `Tuned_RFF` | `51` | `0.9970` | **`0.9978 ± 0.0026`** | `0.9980` | `1.0000` | `0.0111` |
| `banknote_authentication` | `Reduced_Features` (4) | `RandomForest` | `-1` (ensemble) | `0.9933` | `0.9903 ± 0.0040` | `0.9906` | `0.9997` | `0.0416` |
| `banknote_authentication` | `Reduced_Features` (4) | `LogisticRegression` | `5` | `0.9937` | `0.9892 ± 0.0054` | `0.9896` | `0.9997` | `0.0239` |
| `banknote_authentication` | `Reduced_Features` (4) | `StandardMLP` | `193` | `0.9813` | `0.9783 ± 0.0118` | `0.9780` | `0.9967` | `0.1089` |
| `banknote_authentication` | `Reduced_Features` (4) | `CompactMLP` | `37` | `0.9202` | `0.9088 ± 0.0279` | `0.9057` | `0.9576` | `0.3110` |
| `moons` | `Reduced_Features` (2) | `Tuned_RFF` | `51` | `0.9724` | **`0.9825 ± 0.0206`** | `0.9825` | `0.9972` | `0.1156` |
| `moons` | `Reduced_Features` (2) | `RandomForest` | `-1` | `0.9624` | `0.9750 ± 0.0236` | `0.9750` | `0.9941` | `0.1206` |
| `moons` | `Reduced_Features` (2) | `SVM_RBF` | `-1` | `0.9850` | `0.9638 ± 0.0726` | `0.9650` | `0.9988` | `0.1166` |
| `circles` | `Reduced_Features` (2) | `SVM_RBF` | `-1` | `0.9825` | **`0.9850 ± 0.0175`** | `0.9850` | `1.0000` | `0.0980` |
| `circles` | `Reduced_Features` (2) | `Tuned_RFF` | `51` | `0.9850` | `0.9800 ± 0.0198` | `0.9800` | `0.9998` | `0.1107` |
| `circles` | `Reduced_Features` (2) | `RandomForest` | `-1` | `0.9750` | `0.9750 ± 0.0204` | `0.9750` | `0.9959` | `0.1571` |
| `breast_cancer` | `Full_Features` (30) | `SVM_RBF` | `-1` | `0.9678` | **`0.9746 ± 0.0064`** | `0.9726` | `0.9956` | `0.0839` |
| `breast_cancer` | `Full_Features` (30) | `Tuned_RFF` | `51` | `0.9630` | `0.9669 ± 0.0180` | `0.9641` | `0.9907` | `0.1123` |
| `breast_cancer` | `Reduced_Features` (4 PCA) | `StandardMLP` | `193` | `0.9522` | `0.9593 ± 0.0127` | `0.9571` | `0.9906` | `0.1471` |
| `breast_cancer` | `Reduced_Features` (4 PCA) | `LogisticRegression` | `5` | `0.9572` | `0.9585 ± 0.0149` | `0.9547` | `0.9916` | `0.1133` |
| `breast_cancer` | `Reduced_Features` (4 PCA) | `Tuned_RFF` | `51` | `0.9621` | `0.9558 ± 0.0193` | `0.9532` | `0.9924` | `0.1153` |
| `breast_cancer` | `Reduced_Features` (4 PCA) | `SVM_RBF` | `-1` | `0.9564` | `0.9537 ± 0.0217` | `0.9498` | `0.9906` | `0.1279` |

*(Note: `DummyMajority` attained `0.3541`, `0.3333`, `0.3333`, `0.3851` Macro F1 on `banknote`, `moons`, `circles`, `breast_cancer` respectively. `-1` denotes kernel/tree models without fixed parametric count.)*

---

## 4. Held-Out Quantum Policies Across Depolarizing Noise (`Tab05`, `Tab06`, `Tab08`)

### Mean Held-Out Test Macro F1 (`n = 10` Seeds)

| Dataset | Noise `p` | `objective_adaptive` | `FixedDRQ_L4` | `FixedDRQ_L6` | `global_best_fixed` | `noise_unaware` | `rule_based` | `budget_constrained_val` | `NonEntanglingDRQ_Best` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `banknote` | `0.000` | `0.9813` | `0.9903` | `0.9933` | `0.9892` | `0.9813` | `0.9903` | **`0.9925`** | `0.9128` |
| `banknote` | `0.001` | `0.9667` | `0.9903` | `0.9933` | `0.9892` | `0.9813` | `0.9903` | **`0.9922`** | `0.9142` |
| `banknote` | `0.005` | `0.9611` | `0.9899` | **`0.9937`** | `0.9888` | `0.9802` | `0.9746` | `0.9933` | `0.9157` |
| `banknote` | `0.010` | `0.9074` | `0.9899` | **`0.9940`** | `0.9888` | `0.9809` | `0.9750` | `0.9888` | `0.9142` |
| `banknote` | `0.020` | `0.9067` | `0.9892` | **`0.9948`** | `0.9884` | `0.9813` | `0.9067` | `0.9884` | `0.9049` |
| `banknote` | `0.050` | `0.9110` | `0.9747` | `0.8740` | **`0.9865`** | `0.9790` | `0.8385` | `0.9110` | `0.9110` |
| `moons` | `0.000` | `0.9850` | `0.9775` | `0.9925` | `0.9875` | `0.9850` | `0.9775` | `0.9850` | `0.9449` |
| `moons` | `0.001` | `0.9850` | `0.9775` | `0.9925` | `0.9875` | `0.9850` | `0.9775` | `0.9850` | `0.9449` |
| `moons` | `0.005` | `0.9750` | `0.9775` | `0.9900` | `0.9850` | `0.9850` | `0.9475` | `0.9825` | `0.9474` |
| `moons` | `0.010` | `0.9575` | `0.9775` | `0.9900` | `0.9850` | `0.9850` | `0.9475` | `0.9825` | `0.9474` |
| `moons` | `0.020` | `0.9299` | `0.9775` | `0.9925` | `0.9850` | `0.9850` | `0.8972` | `0.9850` | `0.9449` |
| `moons` | `0.050` | `0.9023` | `0.9775` | `0.9850` | `0.9850` | `0.9850` | `0.7861` | `0.9324` | `0.9198` |
| `circles` | `0.000` | `0.9825` | `0.9775` | `0.9800` | `0.9825` | `0.9825` | `0.9775` | `0.9775` | `0.9825` |
| `circles` | `0.001` | `0.9825` | `0.9775` | `0.9800` | `0.9825` | `0.9825` | `0.9775` | `0.9800` | `0.9800` |
| `circles` | `0.005` | `0.9800` | `0.9775` | `0.9800` | `0.9825` | `0.9825` | `0.9649` | `0.9850` | `0.9800` |
| `circles` | `0.010` | `0.9699` | `0.9775` | `0.9800` | `0.9825` | `0.9825` | `0.9649` | `0.9850` | `0.9875` |
| `circles` | `0.020` | `0.9724` | `0.9775` | `0.9800` | `0.9825` | `0.9825` | `0.9750` | `0.9825` | `0.9900` |
| `circles` | `0.050` | `0.9750` | `0.9700` | `0.9800` | `0.9775` | `0.9750` | `0.9388` | `0.9699` | `0.9775` |
| `breast_cancer` *(expl.)* | `0.000` | `0.9183` | `0.9260` | `0.9334` | `0.9173` | `0.9183` | `0.9260` | `0.9280` | `0.9168` |
| `breast_cancer` *(expl.)* | `0.001` | `0.9183` | `0.9270` | `0.9333` | `0.9173` | `0.9183` | `0.9270` | `0.9285` | `0.9167` |
| `breast_cancer` *(expl.)* | `0.005` | `0.9191` | `0.9260` | `0.9360` | `0.9162` | `0.9172` | `0.9224` | `0.9289` | `0.9193` |
| `breast_cancer` *(expl.)* | `0.010` | `0.9201` | `0.9248` | `0.9321` | `0.9162` | `0.9172` | `0.9205` | `0.9187` | `0.9166` |
| `breast_cancer` *(expl.)* | `0.020` | `0.9201` | `0.9234` | `0.9227` | `0.9152` | `0.9172` | `0.9148` | `0.9200` | `0.9173` |
| `breast_cancer` *(expl.)* | `0.050` | `0.9139` | `0.9083` | `0.8437` | `0.9161` | `0.9163` | `0.8627` | `0.9191` | `0.9191` |

*(Mean CNOT counts for `objective_adaptive` across `p = [0.000, 0.001, 0.005, 0.010, 0.020, 0.050]`: `banknote` = `[8.4, 6.0, 4.8, 0.0, 0.0, 0.0]`; `moons` = `[3.4, 3.2, 2.6, 2.4, 1.2, 0.0]`; `circles` = `[4.8, 4.8, 2.8, 2.2, 1.0, 0.0]`; `breast_cancer` = `[1.2, 1.2, 0.6, 0.0, 0.0, 0.0]`, vs fixed `FixedDRQ_L4` = `12.0` on 4q and `4.0` on 2q.)*

---

## 5. Paired Statistical Significance Tests (`Tab10`, `Tab10b`)

### A. `objective_adaptive` vs. `FixedDRQ_L4` (`n = 10` Seeds)

| Dataset (Regime) | `p` | $\Delta\text{F1}$ (95% CI) | CNOT Reduction | Wilcoxon $p_{\text{raw}}$ / $p_{\text{Holm}}$ | Nadeau–Bengio $p_{\text{raw}}$ / $p_{\text{Holm}}$ |
|---|---:|---|---:|---:|---:|
| `banknote` *(NB repeated-holdout)* | `0.000` | `-0.0090` (`[-0.0149, -0.0034]`) | `30.0%` | `0.0312 / 0.0312` | `0.2001 / 0.3366` |
| `banknote` *(NB repeated-holdout)* | `0.001` | `-0.0236` (`[-0.0386, -0.0112]`) | `50.0%` | `0.0039 / 0.0117` | `0.1683 / 0.3366` |
| `banknote` *(NB repeated-holdout)* | `0.005` | `-0.0288` (`[-0.0427, -0.0164]`) | `60.0%` | `0.0020 / 0.0117` | `0.0825 / 0.3273` |
| `banknote` *(NB repeated-holdout)* | `0.010` | **`-0.0825`** (`[-0.0989, -0.0681]`) | `100.0%` | `0.0020 / 0.0117` | **`0.0010 / 0.0052`** |
| `banknote` *(NB repeated-holdout)* | `0.020` | **`-0.0825`** (`[-0.0977, -0.0694]`) | `100.0%` | `0.0020 / 0.0117` | **`0.0006 / 0.0035`** |
| `banknote` *(NB repeated-holdout)* | `0.050` | `-0.0637` (`[-0.0902, -0.0319]`) | `100.0%` | `0.0137 / 0.0273` | `0.0818 / 0.3273` |
| `moons` *(Confirmatory synthetic)* | `0.050` | **`-0.0752`** (`[-0.1177, -0.0401]`) | `100.0%` | **`0.0039 / 0.0234`** | `0.0061 / 0.0366` |
| `circles` *(Confirmatory synthetic)* | `0.000–0.050` | `-0.0076` to `+0.0050` | `-20%` to `100%` | `>= 0.6250 / 1.0000` | `>= 0.4434 / 1.0000` |
| `breast_cancer` *(Exploratory)* | `0.000–0.050` | `-0.0087` to `+0.0055` | `90%` to `100%` | `>= 0.3125 / 1.0000` | `>= 0.5951 / 1.0000` |

### B. `objective_adaptive` vs. `rule_based` (`Tab10b`, High-Noise Advantage)

- **`moons` (`p = 0.050`):** `objective_adaptive = 0.9023` vs `rule_based = 0.7861`, $\Delta = +0.1161$ (`[+0.0687, +0.1686]`), Wilcoxon $p_{\text{Holm}} = 0.0234$.
- **`banknote` (`p = 0.050`):** `objective_adaptive = 0.9110` vs `rule_based = 0.8385`, $\Delta = +0.0725$ (`[+0.0626, +0.0813]`), NB $p_{\text{Holm}} = 0.0004$.
- **`banknote` (`p = 0.010`):** `rule_based = 0.9750` beats `objective_adaptive = 0.9074` ($\Delta = -0.0675$, NB $p_{\text{Holm}} = 0.0107$).
- **`breast_cancer` (`p = 0.050`):** `objective_adaptive = 0.9139` vs `rule_based = 0.8627`, $\Delta = +0.0512$ (`Wilcoxon p_Holm = 0.0117`, exploratory `NB p_Holm = 0.1069`).

---

## 6. Extra Channels, Bell Probe & Hardware-Inspired Aer Simulation (`Tab07`, `Tab12`)

- **Bell-State $ZZ$ Probe ([full_bell_probe_results_v3_1.csv](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_v3_1/full_bell_probe_results_v3_1.csv)):** `channel_identifiable = False` on all `72` rows; under pure `phase_damping` across `p = 0.001..0.050`, $\langle Z_0 Z_1 \rangle = 1.000000$ (`estimated_p_eff = 0.0`). On `phase_damping` at `p = 0.050`, `estimated_rule_based` degrades to `0.8438` (`banknote`) and `0.7861` (`moons`) vs `0.9892` and `0.9775` for `FixedDRQ_L4`.
- **Hardware-Inspired Qiskit Aer Simulation (`Tab12`, Assumed Transmon Params, `10` Seeds, NOT Live QPU):**
  - `banknote` (`270` test samples): `FixedDRQ_L2` (`depth=25.0, CX=6`) F1 `0.9757 ± 0.0161` (fidelity `0.8925`, retention `1.0004`); `FixedDRQ_L4` (`depth=39.6, CX=12`) F1 `0.9895 ± 0.0068` (fidelity `0.7955`, retention `0.9996`); `ObjectiveAdaptive (L2_none)` (`depth=6.0, CX=0`) F1 `0.9052 ± 0.0219` (fidelity `0.9908`, retention `1.0000`).
  - `breast_cancer` (`114` test samples, exploratory): `FixedDRQ_L2` F1 `0.9174 ± 0.0289` (`fid=0.9009`); `FixedDRQ_L4` F1 `0.9240 ± 0.0288` (`fid=0.8033`); `ObjectiveAdaptive (L2_none)` F1 `0.9130 ± 0.0347` (`fid=0.9910`).

---

## 7. Computational Overhead & Clean Active-CPU Timing (`Tab11`, Timing Audits)

| Dataset | Clean Active Seeds | Clean Library Train Mean ± Std (Median) | Excluded Outlier / Reused Seeds | Val Eval Median (`OA`) | Held-Out Test Infer Median (`OA`) |
|---|---:|---:|---|---:|---:|
| `banknote_authentication` | `7 / 10` | `2,442.14 ± 537.72 s` (`2,355.00 s`) | `3` sleep-dilated (`33,077.67 s` mean) | `47.88 s` | `0.8658 s` |
| `breast_cancer` | `4 / 10` | `969.40 ± 218.64 s` (`908.19 s`) | `3` sleep-dilated (`5,777.90 s`), `3` zero-timer (`380.39 s`) | `22.54 s` | `0.3368 s` |
| `circles` | `10 / 10` | `194.78 ± 6.84 s` (`197.46 s`) | None | `1.50 s` | `0.0452 s` |
| `moons` | `10 / 10` | `235.04 ± 94.09 s` (`219.22 s`) | None | `1.57 s` | `0.0467 s` |
