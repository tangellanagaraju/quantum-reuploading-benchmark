# PHASE 14.8 — PUBLICATION-QUALITY METHODOLOGY FIGURE VERIFICATION REPORT

**Research Title:** *Resource-Constrained Architecture Selection for Quantum Data Re-Uploading Classifiers: A Noise-Robustness Benchmarking Study*  
**Scope:** Regeneration of Methodology Figures 01–04 strictly aligned with frozen Protocol v3.2 (`configs/protocol_v3_2.yaml`), verified source code, `VERIFIED_MATHEMATICAL_FORMULATION.md`, and Stage E held-out evaluation records.

---

## 1. Problems Identified in the Original Methodology Figures

Visual inspection of the original PNGs under [results_stage_e/figures/](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/results_stage_e/figures/) (backed up untouched in [figures_backup_pre_phase14_8/](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/figures_backup_pre_phase14_8/)) against source code identified the following defects:

1. **Fig. 01 (`fig01_overall_system_architecture`):**
   - Embedded an internal title (`Figure 01: ...`) and internal engineering labels (`Pre-Test Freeze & Stage E Held-Out Protocol v3.2`, `v2.0-canonical-dag`, `480 Ckpts`, `Pipeline Classical`, `X_test`).
   - Collapsed the workflow into a single linear flow, obscuring separation among **Training (`60%`)**, **Validation (`20%`)**, and **Held-Out Test (`20%`)** data pathways and failing to illustrate that held-out test partitions do not feed back into preprocessing, QNN training, or architecture selection.
   - Omitted explicit disclosure of Breast Cancer Wisconsin's exploratory status (historical Phase 4 seed-42 overlap).
2. **Fig. 02 (`fig02_quantum_data_reuploading_circuit`):**
   - Contained an embedded `Figure 02:` header.
   - Gate labels omitted explicit layer and qubit indexing ($\theta_{\ell,i,0}$, $\theta_{\ell,i,1}$, $\theta_{\ell,i,2}$) and did not state $\alpha = 1$ for clean-trained checkpoints or annotate the entangling stage as topology-dependent.
   - **Visual collision:** CNOT target symbols (`\oplus`) overlapped both the right edge of `RZ` boxes and the measurement (`<Z_i>`) boxes in Block $L$.
   - Bottom equations omitted the explicit normalized positive measurement weight rule $\tilde{w}_i = |w_i| / (\sum_j |w_j| + \varepsilon)$ ($\varepsilon = 10^{-8}$) and explicit logit scaling $\kappa = 3$.
3. **Fig. 03 (`fig03_entanglement_topology_comparison`):**
   - Embedded `Figure 03:` title and used the misleading label **"Noise Decoupled"** in Panel (a) (`none` still undergoes gate and readout noise; it simply contains no two-qubit CNOT gates).
   - **Wire strike-through & missing symbols:** Combined $R_X \cdot R_Y \cdot R_Z$ inside a single box with qubit wires drawn directly across the label text, and drew CNOT targets as empty circles without internal plus (`+`) crossbars.
   - Lacked explicit `(a)`, `(b)`, `(c)` panel headers and clear separation between per-layer gate counts and full-circuit canonical ASAP DAG depth ($3L$, $1+5L$, $7L$ for $n_q=4$), with small text in a wide canvas.
4. **Fig. 04 (`fig04_architecture_selection_algorithm`):**
   - Embedded `Figure 04:` header and internal filename (`controller.py`).
   - **Severe overlap & overflow:** The relative robustness equation overflowed the right border of its box, and a horizontal connector arrow pierced directly through the objective equation $J$.
   - Omitted several required steps: all five hard feasibility constraints, the full deterministic tie-breaking tuple `(J, L_val(p), G_2Q, D, arch_id)`, selection freeze, held-out test isolation, clarification that primary selection uses noisy validation losses $L_{\text{val}}(p)$ rather than a Bell-probe proxy, and explicit distinction from Pareto optimization.

---

## 2. Corrections Implemented in Regenerated Figures

All four figures were regenerated via [scripts/regenerate_phase14_8_methodology_figures.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/scripts/regenerate_phase14_8_methodology_figures.py) into [publication_figures_v2/](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/publication_figures_v2/) using white backgrounds, TrueType embedded vector PDFs (`pdf.fonttype = 42`), a colorblind-safe Okabe-Ito-derived palette paired with distinct border styles (`solid`, `dashed`, `dash-dot`, `dotted`) for grayscale legibility, and zero embedded `"Figure 0X:"` captions:

- **Fig. 01 ([fig01_overall_system_architecture.pdf](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/publication_figures_v2/fig01_overall_system_architecture.pdf)):** Reorganized into **Step 1 (Datasets & Stratified Splits)** feeding **three separated pathways** — **Pathway A (Training, `60%`)**, **Pathway B (Validation & Architecture Selection, `20%`)**, and **Pathway C (Held-Out Test, `20%`)** — with non-crossing orthogonal routing, the Step 8 Freeze Gate, explicit sample counts (`N=1,348` deduplicated Banknote, `N=200` Moons/Circles synthetic, `N=569` exploratory Breast Cancer), and 6 fold-local classical baselines (5-fold train-only CV, 20 Optuna trials for SVM-RBF & RFF).
- **Fig. 02 ([fig02_quantum_data_reuploading_circuit.pdf](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/publication_figures_v2/fig02_quantum_data_reuploading_circuit.pdf)):** Renders a spacious 4-qubit circuit (`|0>^{\otimes 4}`), opaque white/tinted gate boxes for `RX`, `RY`, and `RZ` in Layer `1` and compact `R_Z R_Y R_X` + entangler in Layer `L`, explicit qubit-and-layer indexing ($\theta_{1,i,0}$, $\theta_{1,i,1}$, $\theta_{1,i,2}$) with $\alpha = 1$, generous horizontal clearance before the linear CNOT ladder (annotated *Topology-Dependent Entangling Block (Linear Shown; Alternates with None or Circular)*), `<Z_0>.. <Z_3>` measurements, classical readout node ($\kappa = 3$), and full mathematical definitions including $x_{i\,\mathrm{mod}\,d_x}$ and $\tilde{w}_i$ with $\varepsilon = 10^{-8}$.
- **Fig. 03 ([fig03_entanglement_topology_comparison.pdf](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/publication_figures_v2/fig03_entanglement_topology_comparison.pdf)):** Uses three stacked full-width horizontal panels **(a)** Non-Entangling (**No CNOT Gates** — never "Noise Decoupled"), **(b)** Linear (`q0->q1`, `q1->q2`, `q2->q3`), and **(c)** Circular (`+ q3->q0`), with separate opaque `RX`, `RY`, `RZ` boxes (`zorder` above qubit wires), standard `\oplus` CNOT targets, explicit step timing labels, and side-by-side per-layer gate counts vs. full-circuit ASAP logical depths ($3L$, $1+5L$, $7L$, noting $L=6$ circular reaches $D=42 > 35$ and is excluded).
- **Fig. 04 ([fig04_architecture_selection_algorithm.pdf](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/publication_figures_v2/fig04_architecture_selection_algorithm.pdf)):** Presents an 11-step clean flowchart with orthogonal non-crossing arrows covering the 12-candidate pool, canonical ASAP resource accounting, all five hard constraints ($n_q \le 4$, $D \le 35$, $G_{2\text{Q}} \le 24$, $G_{\text{tot}} \le 100$, $P \le 80$), infeasible pruning branch, validation loss evaluation under Kraus noise (`0.001..0.030`), normalized resources ($G_{\text{norm}} = \min(1, G_{2\text{Q}}/24)$, $D_{\text{norm}} = \min(1, D/35)$), robustness loss $R(a,p) = |L_{\text{val}}(p) - L_{\text{val}}(0)| / (|L_{\text{val}}(0)| + 10^{-6})$, scalarized objective $J(a,p) = L_{\text{val}}(p) + 0.15\,G_{\text{norm}} + 0.10\,D_{\text{norm}} + 0.20\,R$, deterministic tie-breaking tuple `(J, L_val(p), G_2Q, D, arch_id)`, selection freeze, one-time held-out evaluation, explicit classification as **scalarized constrained selection (not Pareto optimization)**, and explicit separation of exploratory Bell-state $ZZ$ probing.

---

## 3. Source Code, Configuration & Formulation Audit

Every equation, constraint, index, and workflow step was verified directly against:
- [src/adaptive_circuits/adaptive_qnn.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/adaptive_circuits/adaptive_qnn.py) (`_build_train_qnode`, `_build_eval_qnode`, `_normalized_meas_weights`, `predict_proba` with `alpha=1.0`, `logit_scale=3.0`, `1e-8` denominator regularization, `[-15, 15]` clipping).
- [src/optimization/resource_optimizer.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/optimization/resource_optimizer.py) (`compute_dag_circuit_depth`, `compute_canonical_circuit_resources`, `is_architecture_feasible`, `compute_normalized_resources`, `compute_robustness_loss`, `evaluate_multi_objective_score`).
- [src/optimization/controller.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/optimization/controller.py) (`select_architecture` using noisy validation losses directly for `objective_adaptive`, sorted deterministically by `(score, v_loss, cand.cnot_gates, cand.circuit_depth, cand.arch_id)`).
- [configs/protocol_v3_2.yaml](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/configs/protocol_v3_2.yaml) (`max_qubits=4`, `max_circuit_depth=35`, `max_cnot_gates=24`, `max_total_gates=100`, `max_trainable_parameters=80`, `lambda_g=0.15`, `lambda_d=0.10`, `lambda_r=0.20`, dataset sizes & regimes).
- [VERIFIED_MATHEMATICAL_FORMULATION.md](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/VERIFIED_MATHEMATICAL_FORMULATION.md).

---

## 4. Regenerated Artifacts, Dimensions & Typography Verification

| Figure Stem | Output PDF | Output PNG (600 DPI) | Rendered Size (px) | Physical Size @ 600 DPI | Embedded Fonts | Source Font Sizes | `LayoutTracker` Result |
|---|---|---|---|---|---|---|---|
| `fig01_overall_system_architecture` | `publication_figures_v2/fig01_overall_system_architecture.pdf` (57,496 B) | `publication_figures_v2/fig01_overall_system_architecture.png` (1,412,642 B) | `4336 x 4841` | `7.23 x 8.07 in` (`183.6 x 204.9 mm`) | TrueType (`Type 42`) | `9.0 - 9.4 pt` | Passed (`0` overflows, `0` collisions) |
| `fig02_quantum_data_reuploading_circuit` | `publication_figures_v2/fig02_quantum_data_reuploading_circuit.pdf` (59,401 B) | `publication_figures_v2/fig02_quantum_data_reuploading_circuit.png` (769,174 B) | `4336 x 3297` | `7.23 x 5.50 in` (`183.6 x 139.6 mm`) | TrueType (`Type 42`) | `9.0 - 9.6 pt` | Passed (`0` overflows, `0` collisions) |
| `fig03_entanglement_topology_comparison` | `publication_figures_v2/fig03_entanglement_topology_comparison.pdf` (39,436 B) | `publication_figures_v2/fig03_entanglement_topology_comparison.png` (848,499 B) | `4336 x 3772` | `7.23 x 6.29 in` (`183.6 x 159.7 mm`) | TrueType (`Type 42`) | `9.0 - 9.8 pt` | Passed (`0` overflows, `0` collisions) |
| `fig04_architecture_selection_algorithm` | `publication_figures_v2/fig04_architecture_selection_algorithm.pdf` (49,344 B) | `publication_figures_v2/fig04_architecture_selection_algorithm.png` (1,101,001 B) | `4336 x 4515` | `7.23 x 7.53 in` (`183.6 x 191.1 mm`) | TrueType (`Type 42`) | `9.0 - 9.5 pt` | Passed (`0` overflows, `0` collisions) |

- **Print Legibility:** Because all four multi-block methodology schematics are designed for full double-column journal width (`175 mm`), scaling `183.6 mm` to `175 mm` applies a factor of `0.953`, preserving effective printed text sizes at **`8.6 - 9.3 pt`** cleanly across the page.
- **Visual Inspection:** Every final 600 DPI PNG was visually inspected end-to-end with no text clipping, box overflows, wire strike-throughs, CNOT/measurement overlaps, or arrow-label collisions.

---

## 5. Remaining Limitations & Layout Notes

- Figures 01–04 are intended for **double-column (`~175 mm`)** placement in LaTeX (`\begin{figure*}...\includegraphics[width=\textwidth]{...}\end{figure*}`); shrinking them to single-column (`85 mm`) width is not recommended because effective font size would drop below `4.5 pt`.
- Figure captions and numbers (`Figure 1`, `Figure 2`, etc.) were intentionally omitted from the image files so they can be typeset natively in Overleaf.

---

## 6. Cryptographic Integrity & Non-Interference Confirmation

No models were retrained, no experiments were rerun, and no datasets, checkpoints, experimental CSVs, or original figure directories were modified:

- **Frozen Quantum Checkpoints (`480 / 480` Verified):**
  - `FINAL_MODEL_MANIFEST.json`: **`360 / 360`** `.npz` checkpoint SHA-256 hashes verified intact.
  - `results_v3_2/V3_2_MODEL_MANIFEST.json`: **`120 / 120`** Banknote `.npz` checkpoint SHA-256 hashes verified intact.
- **Critical Source & Configuration Files (`19 / 19` Verified):** All `19` entries in `FINAL_MODEL_MANIFEST.json["critical_file_sha256"]` match identically.
- **Original Figures Backup (`24 / 24` Verified):** All `24` files backed up in `figures_backup_pre_phase14_8/` match the untouched originals under `results_stage_e/figures/` and `results_v3_1/figures/` byte-for-byte.
- **Stage E Held-Out Results (SHA-256 Verified):**
  - `results_stage_e/pretest_verification_report.json`: `eb54dd3f9d0ac4c6458d732b0fe922547b17952b445d6aaabcaf2e365e08320a`
  - `results_stage_e/stage_e_candidate_test_results.csv`: `e22eac8efcd692d72c8a1cda19bbae0dca4f0e16381d71acad0f769a98befd7a`
  - `results_stage_e/stage_e_policy_test_results.csv`: `306cd749a6dd336f70064439c89d0997b6bdef939389982ffb0e273dbe3c81a3`
  - `results_stage_e/stage_e_ablation_test_results.csv`: `b7ed8d0865fcb404b3174acfe1394b2f77a48a31f50d1f967b4b8821bd14bd57`
  - `results_stage_e/stage_e_noise_channels_test_results.csv`: `70628ec856caea3408795020499c13f829ddbe65e3866ed38d43212c1c9bccfb`
  - `results_stage_e/stage_e_hardware_inspired_test.csv`: `7127fbdefe22c85ac512f6cd7f9dd3f3d8a2ea3bfa8b16101ef69b85b8ec0bdb`
  - `results_stage_e/stage_e_independent_metric_verification.csv`: `ebff38fc0a1ebd90bfd9b41054644d76bb1a490b19c2cc8b679ca1b3dbeb0b6b`
