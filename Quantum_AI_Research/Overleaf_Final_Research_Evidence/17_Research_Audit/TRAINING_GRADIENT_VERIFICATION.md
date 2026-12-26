# Quantum Model Training & Automatic Differentiation Verification Report (Phase 13A)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Date:** 2026-12-01  
**Status:** **VERIFIED** (Core `src/` modules, `tests/test_training_gradients.py`, and `results_v2/pilot/` models)

---

## 1. Root Causes Identified in Pre-Correction Codebase

1. **Autodiff Graph Severing via `float()` Casts:**
   - Pre-correction QNodes in legacy experiment scripts (`scripts/run_final_experiments.py` L203/249/310, `scripts/run_ablation_studies.py` L97–99, `scripts/run_final_evaluation.py` L97–99) and `src/` modules cast variational parameters to Python `float(weights[...])`, breaking `pennylane.numpy` / Autograd gradient tracing.
   - Optimization steps wrapped objective evaluations in `float(np.mean(...))` (`scripts/run_ablation_studies.py` L115, `scripts/run_final_evaluation.py` L114, `scripts/run_final_experiments.py` L228), returning zero gradients to `qml.GradientDescentOptimizer` / `AdamOptimizer`.
2. **Silent Fallback from `backprop` to Slow `parameter-shift` in PennyLane 0.45.1:**
   - `getattr(dev, "short_name", "")` evaluates to `None` in PennyLane `0.45.1`, causing QNodes to treat `default.qubit` as non-backprop devices (~30x slowdown). Fixed by inspecting `getattr(dev, "name", "")`.
3. **Inverted Label / Decision Boundary Convention:**
   - Legacy scripts evaluated predictions as `int(np.mean(...) < 0.0)` while optimizing `-lbl * expectation` for `lbl in {-1, +1}`, inverting class semantics depending on weight sign and collapsing validation Macro F1 to `0.3211–0.4765` in `results/tables/statistical_test_results.csv`.
4. **Unvectorized Sample-by-Sample Overhead:**
   - Rebuilt `NoiseAwareAdaptiveDRQ` (`src/adaptive_circuits/adaptive_qnn.py`) to support native batched QNode inputs (`x[..., i % x_dim]`), simultaneous trainable `weights`, `meas_weights`, and `bias`, smooth `logaddexp` binary cross-entropy loss, early stopping on validation loss, and `.npz`/`.json` checkpoint serialization.

---

## 2. Corrected Training & Loss Formulation (`src/`)

- **Trainable Tensors:** `pnp.array(..., requires_grad=True)` for circuit parameters (`weights`), observable weights (`meas_weights`), and scalar `bias`.
- **Differentiation Mode:** `diff_method="backprop"` with `interface="autograd"` on `default.qubit`; `diff_method="best"` with `interface="autograd"` on `default.mixed` (noisy simulation).
- **Aligned Loss & Probability Mapping:** Given binary labels $y \in \{0, 1\}$, signed targets $y_{\pm} = 2y - 1 \in \{-1, +1\}$, weighted Pauli-Z expectation $e(x)$, trainable scalar bias $b$, and fixed `logit_scale` $\kappa = 3.0$:
  $$\text{logit}(x) = \kappa \cdot (e(x) + b), \qquad P(y=1 \mid x) = \sigma(\text{logit}(x)), \qquad \mathcal{L}_{\mathrm{BCE}}(x, y) = \mathrm{logaddexp}\big(0,\,-y_{\pm}\,\text{logit}(x)\big).$$
- **Fixed Core Modules:** `src/quantum_models/vqc.py`, `src/quantum_models/qnn.py`, `src/quantum_models/feature_maps.py`, `src/adaptive_circuits/adaptive_qnn.py`, `src/adaptive_circuits/noise_aware_drq.py`.
- **Preserved Legacy Audit Files:** Original broken loops in `scripts/run_final_experiments.py`, `run_ablation_studies.py`, and `run_final_evaluation.py` remain untouched per `CORR-01` and are bypassed by `scripts/run_pilot_revalidation_v2.py`.

---

## 3. Automated Verification & Empirical Evidence

### 3.1 Regression Suite Verification
Executed full test suite cleanly after all final edits:
```powershell
.venv\Scripts\python.exe -m pytest tests/ -v
```
**Result (`results_v2/pilot/logs/pytest_full_regression.log`):**
- **`244 passed, 1 warning in 105.08s (0:01:45)`** (0 failed, 0 skipped).
- Key checks inside `tests/test_training_gradients.py`:
  1. `test_autodiff_vs_finite_difference_agreement`: verifies `qml.grad` matches central finite difference ($\epsilon = 10^{-5}$) to `rtol=1e-3, atol=1e-4`, finite values, and gradient norm $\|\nabla\| > 10^{-4}$.
  2. `test_models_update_weights_reduce_loss_and_overfit_toy_data`: confirms strict parameter movement ($\|\Delta w\| > 0$), monotonic loss reduction, and >90% accuracy on linearly separable toy data across `NoiseAwareAdaptiveDRQ`, `VariationalQuantumClassifier`, and `ConfigurableQNN`.
  3. `test_train_drq_and_hybrid_and_legacy_adaptive_learn_toy_data`: validates `train_drq`, `train_hybrid_qnn`, and `train_adaptive_drq`.
  4. `test_prediction_label_convention_alignment`: verifies $y=1 \implies P(y=1 \mid x) \ge 0.5$ and logit sign consistency.
  5. `test_seed_reproducibility`: guarantees bitwise/exact determinism for fixed RNG seeds.

### 3.2 Pilot Training Recovery Evidence (`results_v2/pilot/pilot_policy_comparison.csv`)
| Dataset | Policy | Noise Rate $p$ | Mean Val Macro F1 | Mean Val Loss | CNOT Gates |
|---|---|---:|---:|---:|---:|
| `breast_cancer` | `FixedDRQ_L1` | 0.000 | 0.9276 | 0.3255 | 3.0 |
| `breast_cancer` | `FixedDRQ_L4` | 0.000 | 0.9617 | 0.1457 | 12.0 |
| `breast_cancer` | `FixedDRQ_L6` | 0.000 | 0.9761 | 0.1479 | 18.0 |
| `breast_cancer` | `objective_adaptive` | 0.050 | **0.9569** | 0.1939 | **0.0** |
| `breast_cancer` | `FixedDRQ_L4` | 0.050 | 0.9519 | 0.3431 | 12.0 |
| `moons` | `FixedDRQ_L1` | 0.000 | 0.7605 | 0.5289 | 1.0 |
| `moons` | `FixedDRQ_L4` | 0.000 | **0.9875** | 0.1715 | 4.0 |
| `moons` | `objective_adaptive` | 0.050 | 0.9374 | 0.3296 | **0.0** |

**Conclusion:** Autodiff, nonzero gradient propagation, parameter updates, loss minimization, and label alignment are completely verified across both unit tests and `v2` pilot benchmarks.
