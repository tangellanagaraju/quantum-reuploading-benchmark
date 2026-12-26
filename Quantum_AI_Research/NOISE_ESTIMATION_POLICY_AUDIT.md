# Noise Estimation & Architecture Selection Policy Audit (Phase 13E — Priority 2)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Audit Date:** 2026-12-02  
**Inspected Modules:**  
- [src/optimization/controller.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/optimization/controller.py)  
- [src/optimization/resource_optimizer.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/optimization/resource_optimizer.py)  
- [src/adaptive_circuits/noise_aware_drq.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/adaptive_circuits/noise_aware_drq.py)  
- [scripts/run_full_revalidation_v3_1.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/scripts/run_full_revalidation_v3_1.py)

---

## 1. Critical Finding: `objective_adaptive` vs. `estimated_noise_adaptive` Identicality Defect

An independent audit across all **`180` depolarizing pairs** (`results_v3_1/full_policy_comparison_v3_1.csv`) and **`270` multi-channel pairs** (`results_v3_1/full_noise_channel_robustness_v3_1.csv`) confirms:

- **Depolarizing Sweep (`180 / 180` pairs):** `objective_adaptive` and `estimated_noise_adaptive` selected the **exact same `arch_id` in `180 / 180` (`100.0%`) conditions** with **`0.0` max Macro-F1 difference**, even though `p_est_used` from the Bell-state parity probe differed from true `p` by a mean absolute discrepancy of `0.003583` (`0.0379` vs `0.0500` at `p=0.050`).
- **Multi-Channel Sweep (`270 / 270` pairs):** `objective_adaptive` and `estimated_noise_adaptive` again selected the **exact same `arch_id` in `90 / 90` `amplitude_damping`, `90 / 90` `bit_flip`, and `90 / 90` `phase_damping` conditions** (`450 / 450 = 100.0%` identical overall!).

### Root Cause in Source Code ([src/optimization/controller.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/optimization/controller.py))
In `scripts/run_full_revalidation_v3_1.py`:
- `objective_adaptive` passes `validation_losses=depol_losses[p]` and `p_eff=p`.
- `estimated_noise_adaptive` passes the **same** empirical noisy validation loss vector `validation_losses=depol_losses[p]` and `p_eff=p_est`.
- Inside `NoiseAwareController.select_architecture(..., policy="objective_adaptive")` (`src/optimization/controller.py` L273–296), `p_eff` is **NEVER used in computing `v_loss`, `id_loss`, `l_robust`, or `evaluate_multi_objective_score(...)`**. Scalar `p_eff` is only recorded in `decision_log["p_eff"]` and passed to cosmetic logging (`angle_scaling`).

---

## 2. Where Bell Probe Estimation (`p_est`) Actually Enters Decisions

By contrast, `policy="rule_based"` explicitly branches on `p_eff` (`get_noise_adaptive_depth(p_eff)` mapping `p < 0.002 -> L4_linear`, `< 0.015 -> L2_linear`, `< 0.04 -> L2_none`, `>= 0.04 -> L1_none`). Comparing `rule_based` (known true `p`) vs. `estimated_rule_based` (Bell-estimated `p_est`) in `results_v3_1/full_noise_channel_robustness_v3_1.csv`:

| Noise Channel (`p=0.050`) | Bell `parity_z0_z1` | Bell `estimated_p_eff` | `abs_estimation_error` | `RB` vs `ERB` Match Rate (All `p`) | Behavior & Scientific Interpretation |
|---|---:|---:|---:|---:|---|
| `depolarizing` | `0.812516` | `0.037936` | `0.012064` | N/A (`estimated_rule_based` only in multichannel) | Underestimates true `0.050` because parity decay formula assumes idealized 4-round depolarizing channel. |
| `bit_flip` | `0.725585` | `0.057800` | `0.007800` | `60 / 90` | Overestimates depolarizing-equivalent rate; at `p=0.05`, both select `L1_none`. |
| `amplitude_damping` | `0.913602` | `0.016756` | `0.033244` | `30 / 90` | Severely underestimates `0.050` (`0.0168`), choosing `L2_linear` instead of `L1_none`. |
| `phase_damping` | **`1.000000`** | **`0.000000`** | **`0.050000` (`100%` error)** | **`0 / 90`** | **100% blind to pure dephasing** (`(Z \otimes Z)` commutes with phase damping), forcing `estimated_rule_based` to keep deep `L4_linear` (`12` CNOTs on BC). |

---

## 3. Mandatory Manuscript & Protocol Corrections

1. **Do NOT present `estimated_noise_adaptive` as an independent noise-estimated variant of `objective_adaptive`.** Because `objective_adaptive` relies strictly on **empirical noisy validation loss `L_val(a; rho_p)`** evaluated directly on the target noisy channel (which naturally senses *all* channels including phase damping) without consulting `p_eff`, calling the two separate methods creates artificial duplication (`450 / 450` identical selections).
2. **Accurate Scientific Framing:**
   - **NA-ADR-HQNN (`objective_adaptive`)** is an **empirical validation-driven, noise-aware controller** that directly evaluates `L_val(a; p)` and `L_robust(a; p)` without relying on a parametric noise-rate estimate `p_eff`.
   - The **Bell-State ZZ Parity Probe** acts solely as the input sensor for the heuristic `rule_based` / `estimated_rule_based` baseline, empirically demonstrating why single-basis ZZ parity probing fails on phase-damping channels (`0 / 90` match, `p_est = 0.0000`) and why direct empirical validation loss or multi-basis ($XX/YY/ZZ$) tomography is required.
