# Experimental Results Summary (Verified Protocol v3.1, $n=10$ Seeds)

**Protocol:** `3.1-phase13c` | **Execution Wall Time:** `55.15 min` (`3308.71s`) | **Total Verified Records:** `7,992`  
**Partition Scope:** Validation splits only (`breast_cancer` $N_{\text{val}}=114$; `moons` & `circles` $N_{\text{val}}=40$; **20% Held-Out Test Split remains strictly LOCKED**, `test_split_accessed: false`).

---

## 1. Classical Baselines (`tab04_classical_baselines.csv`)

Across `n=10` seeds, `Reduced_Features` ($d=4$ PCA for BC; $d=2$ for Moons/Circles):
- **`DummyMajority` floor:** `0.3858 ± 0.0017` (`breast_cancer`), `0.3333 ± 0.0000` (`moons`, `circles`).
- **`Tuned_RFF` (`RBFSampler(50)` + `LogisticRegression`, 51 params, 5-fold train-CV):** **`0.9583 ± 0.0245`** (`breast_cancer` Reduced; `0.9649` Full), **`0.9799 ± 0.0231`** (`moons` Reduced; `0.9825` Full), **`0.9900 ± 0.0175`** (`circles` Reduced; `0.9850` Full).
- **`SVM_RBF`:** **`0.9601 ± 0.0227`** (`breast_cancer` Reduced; `0.9697` Full), **`0.9624 ± 0.0318`** (`moons`), **`0.9900 ± 0.0175`** (`circles`).
- **`CompactMLP` (`hidden=(6,)`, 37/25 params Reduced):** **`0.9264 ± 0.0397`** (`breast_cancer`), **`0.8771 ± 0.0548`** (`moons`), **`0.6105 ± 0.1499`** (`circles`, showing high sensitivity to compact MLP initialization on radial boundaries).
- **Hypothesis $H_2$ Confirmation:** Strong classical nonlinear kernel/Fourier baselines (`SVM_RBF`, `Tuned_RFF`) consistently match or exceed compact quantum DRQ classifiers across all three datasets cleanly on noiseless validation splits.

---

## 2. Quantum Policies Under Depolarizing Noise (`tab05`, `tab06`, `tab10`, $n=10$ Seeds)

| Dataset | Noise $p$ | `FixedDRQ_L4` F1 (CNOT) | `budget_constrained_val` F1 (CNOT) | `objective_adaptive` F1 (CNOT) | Paired $\Delta\mathrm{F1}$ (95% Bootstrap CI) vs L4 | CNOT Savings |
|---|---:|---:|---:|---:|---|---:|
| **`breast_cancer`** | `0.000` | `0.9398` (`12.0`) | **`0.9563`** (`15.6`) | `0.9238` (`1.2`) | `-0.0160 [-0.0359, +0.0022]` ($p_{\text{Holm}}=0.523$) | **90.0%** |
| **`breast_cancer`** | `0.020` | **`0.9413`** (`12.0`) | `0.9273` (`1.2`) | `0.9145` (`0.0`) | `-0.0268 [-0.0426, -0.0121]` ($p_{\text{Holm}}=0.082$) | **100.0%** |
| **`breast_cancer`** | `0.050` | **`0.9208`** (`12.0`) | `0.9145` (`0.0`) | `0.9126` (`0.0`) | `-0.0083 [-0.0263, +0.0115]` ($p_{\text{Holm}}=0.523$) | **100.0%** |
| **`circles`** | `0.000` | `0.9850` (`4.0`) | `0.9875` (`8.2`) | **`0.9925`** (`4.8`) | `+0.0075 [0.0000, +0.0175]` ($p_{\text{Holm}}=1.000$) | `-20.0%` |
| **`circles`** | `0.020` | `0.9850` (`4.0`) | **`0.9900`** (`4.8`) | `0.9875` (`1.0`) | `+0.0025 [-0.0075, +0.0125]` ($p_{\text{Holm}}=1.000$) | **75.0%** |
| **`circles`** | `0.050` | `0.9875` (`4.0`) | **`0.9925`** (`1.0`) | `0.9850` (`0.0`) | `-0.0025 [-0.0150, +0.0100]` ($p_{\text{Holm}}=1.000$) | **100.0%** |
| **`moons`** | `0.005` | `0.9825` (`4.0`) | **`0.9875`** (`5.2`) | **`0.9850`** (`2.6`) | `+0.0025 [-0.0100, +0.0175]` ($p_{\text{Holm}}=1.000$) | **35.0%** |
| **`moons`** | `0.020` | `0.9825` (`4.0`) | **`0.9875`** (`3.4`) | `0.9650` (`1.2`) | `-0.0175 [-0.0375, +0.0051]` ($p_{\text{Holm}}=0.977$) | **70.0%** |
| **`moons`** | `0.050` | **`0.9825`** (`4.0`) | `0.9725` (`1.2`) | **`0.9172`** (`0.0`) | **`-0.0653 [-0.0881, -0.0426]` ($p_{\text{Holm}}=0.0234^*$)** | **100.0%** |

**Critical Scientific Synthesis:**
1. **`breast_cancer`:** Because PCA reduces Breast Cancer to 4 mostly separable components, eliminating 100% of CNOT gates at $p=0.050$ incurs only `-0.0083` Macro F1 difference vs `FixedDRQ_L4` while significantly beating heuristic `rule_based` (`0.8810`, $p_{\text{Holm}}=0.0234$). *(Note: `budget_constrained_val` and `unconstrained_val_tuned` matched identically because `L6_circular` at depth `42` never won minimum validation loss.)*
2. **`circles`:** Radial 2D boundary requires zero two-qubit entanglement under data re-uploading (`objective_adaptive` retains `0.9850` at `p=0.050` with `0.0` CNOTs).
3. **`moons` Negative/Limitation Finding:** Under heavy depolarizing noise (`p=0.050`), the fixed penalties $(\lambda_g=0.15, \lambda_d=0.10, \lambda_r=0.20)$ over-pruned entanglement to `0.0` CNOTs, causing a statistically significant **`-0.0653` Macro F1 loss** ($p_{\text{Holm}}=0.0234$, Cohen's $d_z=-1.7156$).

---

## 3. Ablations, Multi-Channel Noise, Overheads & Aer Simulation (`tab07`, `tab09`, `tab11`, `tab12`)

- **Penalty Ablations (`tab09`, `moons` $p=0.050$):** Removing resource penalties (`budget_constrained_val`: `0.9725`, `1.2` CNOTs) or setting $\lambda_r=0$ (`ablation_no_robustness_penalty`: `0.9675`, `1.2` CNOTs) recovers `+0.050–0.055` Macro F1 over full `objective_adaptive` (`0.9172`) while still saving `70%` of CNOTs — proving sensitivity to robustness penalty tuning!
- **Multi-Channel Known-$p$ vs. Bell-Probe (`tab07`, `phase_damping` $p=0.050$):** `estimated_rule_based` misread $\hat{p}_{\mathrm{eff}}=0$ under phase damping and stuck to `L4_linear` (`0.9415` BC, `0.9825` Moons), whereas true-$p$ `rule_based` collapsed to `L1_none` (`0.8853` BC, `0.8246` Moons). Objective validation selection (`objective_adaptive` / `estimated_noise_adaptive`) produced identical architectures because selection relies predominantly on empirical noisy validation loss $L_{\mathrm{val}}(p)$ rather than $\hat{p}_{\mathrm{eff}}$.
- **Hardware-Inspired Aer (`tab12`, `breast_cancer` 10 seeds $\times$ 114 samples):** Transmon-inspired state fidelity improves from **`0.8048 ± 0.0024`** (`FixedDRQ_L4`, transpiled depth `40.6`, `12` CX, HW F1 `0.9387`) to **`0.9911 ± 0.0002`** (`ObjectiveAdaptive`, depth `6.0`, `0` CX, HW F1 `0.9136`, F1 retention `1.000`).
- **Overhead Decomposition (`tab11`):** On `breast_cancer`, `objective_adaptive` slashes inference latency to **`0.4248s`** (vs `2.4291s` `FixedDRQ_L4`, **5.7x faster**), at the cost of **`908.19s`** median offline library training + **`21.69s`** noisy validation search (vs `107.39s` training `FixedDRQ_L4` once).
