# Adaptive Architecture Controller Verification Report (Phase 13A)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-01  
**Status:** **VERIFIED** (Controller implementation, unit tests, and 2-seed pilot decisions; 10-seed full sweep **PENDING** approval)

---

## 1. Pre-Correction Defect Identified

In `scripts/run_final_experiments.py` and `experiments/run_comprehensive_benchmarks.py` (L341–343, L419–421), architecture selection did **not** invoke the multi-objective controller (`NoiseAwareController`) over independently trained candidates. Instead:
- Hardcoded noise thresholds (`if p < 0.005 ... elif p < 0.02 ...`) picked depths heuristically.
- CNOT-pruned evaluation reused weights trained for a different `FixedDRQ_L2` topology without retraining.

---

## 2. Corrected Controller Architecture (`src/optimization/controller.py`)

- **Candidate Search Space (`generate_candidate_space`):** 12 distinct architectures per `(dataset, seed, noise_rate)`:
  - Re-uploading blocks: $L \in \{1, 2, 4, 6\}$
  - Entanglement topologies: `["none", "linear", "circular"]`
- **Independent Training:** Every candidate architecture (`L1_none` through `L6_circular`) is trained independently on `X_train` with validation loss measured on `X_val` (`192` candidate training runs logged in `results_v2/pilot/pilot_candidate_results.csv`).
- **Feasibility & Multi-Objective Scoring (`src/optimization/resource_optimizer.py`):**
  - Hard resource limits (`ResourceBudget`): `max_circuit_depth=35`, `max_cnot_gates=24`, `max_total_gates=100`, `max_trainable_parameters=80`.
  - Objective minimized over feasible candidates:
    $$J = L_{\mathrm{val}}(c) + \lambda_g \frac{\mathrm{CNOT}(c)}{24} + \lambda_d \frac{\mathrm{Depth}(c)}{35} + \lambda_r L_{\mathrm{rob}}(c), \qquad (\lambda_g, \lambda_d, \lambda_r) = (0.15, 0.10, 0.20).$$
- **Ablation Policies Benchmarked (5 controller policies + 4 fixed baselines):**
  1. `objective_adaptive` (`Objective_NA_ADR_HQNN`) — full multi-objective controller
  2. `rule_based` — legacy threshold baseline (`noise <= 0.005 -> L4`, `<= 0.015 -> L2_linear`, etc.)
  3. `noise_unaware` — selects architecture at $p=0.0$ and keeps it fixed under noise
  4. `resource_unaware` — sets $\lambda_g = \lambda_d = \lambda_r = 0$ at each noise rate
  5. `per_noise_val_tuned` — pure validation-loss oracle baseline at each noise rate
  6. `FixedDRQ_L1`, `FixedDRQ_L2`, `FixedDRQ_L4`, `FixedDRQ_L6` (all `linear` entanglement)

---

## 3. Verified Pilot Selection Behavior (`results_v2/pilot/pilot_architecture_decisions.csv`)

### 3.1 Breast Cancer (`n_qubits=4`, `80` total logged decisions across both datasets)
- **`objective_adaptive`:** Selected **`L2_none` (0 CNOTs, depth 6)** across seeds `42` and `123` for all noise rates $p \in \{0.000, 0.005, 0.020, 0.050\}$, achieving **0.9569** mean Macro F1 across all noise rates (`selection_time_s`: `0.69–1.28s` at $p=0.0$, `10.73–13.79s` at $p > 0$ using `default.mixed` over 12 candidates). At $p=0.050$, it outperformed `FixedDRQ_L4` (`0.9519`, 12 CNOTs) and `rule_based` (`0.9210`, `L1_none`) while eliminating 100% of CNOT gates.
- **`resource_unaware`:** Selected higher-CNOT circuits when noise was low (`L4_linear` at $p=0.0, 0.005$ on seed 42; `L6_linear` at $p=0.0$ on seed 123), converging to `L2_none` at $p \ge 0.020$ (`0.9569`).

### 3.2 Two Moons (`n_qubits=2`, Important Task-Specific Limitation Observed)
- At **$p=0.000$**: `objective_adaptive` chose `L4_linear` (`4.0` CNOTs, **0.9875** Macro F1), matching `FixedDRQ_L4`.
- At **$p=0.005$**: `objective_adaptive` chose 2-CNOT topologies (`L2_linear` on seed 42, `L2_circular` on seed 123), preserving **0.9875** Macro F1 while cutting CNOT count by **50%** (`2.0` vs `4.0`).
- At **$p=0.020$ & $p=0.050$**: Strong resource/robustness penalties pushed `objective_adaptive` to prune CNOTs down to `1.0` (`p=0.020`) and `0.0` (`p=0.050`, e.g., `L2_none`/`L4_none`), lowering mean Macro F1 from **`0.9875`** (`FixedDRQ_L4`) to **`0.9374–0.9375`** (-5.0% Macro F1). Meanwhile `per_noise_val_tuned` (`L4_linear` at `p=0.02`, 1-CNOT at `p=0.05`) maintained **`0.9750–0.9875`**.

---

## 4. Scientific Takeaway & Verification Status

- **Verified Capabilities:** `test_controller_policies_and_candidate_space` in `tests/test_training_gradients.py` and `tests/test_adaptive_controller.py` passed cleanly inside the **244/244** full pytest suite (`results_v2/pilot/logs/pytest_full_regression.log`). Selection overhead (`selection_time_s`, `n_candidates_evaluated=12`) is explicitly tracked.
- **Honest Scientific Finding:** Multi-objective pruning eliminates 100% of noisy CNOT gates without accuracy loss on linearly/quasi-smoothly separable PCA-Breast Cancer features (`0.9569`), whereas on strongly nonlinear 2-qubit Two Moons, aggressive CNOT pruning at $p \ge 0.02$ trades ~5% Macro F1 for lower gate error—an empirical boundary condition that must be reported transparently rather than hidden.
