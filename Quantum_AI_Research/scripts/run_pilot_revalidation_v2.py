"""
scripts/run_pilot_revalidation_v2.py
====================================
Phase 13A — Pilot Revalidation Benchmark (Corrections 2–9 Checkpoint)
Author: Tangella Nagaraju
Project: NA-ADR-HQNN Research

Writes exclusively to `results_v2/pilot/` — original `results/` is NEVER overwritten.
Test split remains strictly LOCKED (`val` split only).

Covers:
  1. Classical & Majority-Class Baselines on full & PCA-reduced features
  2. Fair independent training of all 12 candidate architectures (L in {1,2,4,6} x {none,linear,circular})
     with saved checkpoints (.npz + .json) and finite/nonzero gradient checks
  3. Bell-state noise probe accuracy, shot variance, and channel non-identifiability check
  4. Architecture selection comparison across 6 policies using real NoiseAwareController
  5. Checkpoint-matched Hardware-Inspired Aer open-system simulation (ideal vs noisy)
  6. Exact runtime profiling for computational budget estimation of full 10-seed sweep
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_circuits.adaptive_qnn import NoiseAwareAdaptiveDRQ  # noqa: E402
from src.adaptive_circuits.noise_aware_drq import run_bell_state_noise_probe  # noqa: E402
from src.datasets import load_raw_dataset, prepare_stratified_splits, preprocess_features  # noqa: E402
from src.hardware_validation import (  # noqa: E402
    build_calibrated_noise_model,
    compute_circuit_state_fidelity,
    create_qiskit_drq_circuit,
    evaluate_hardware_calibrated_circuit,
    transpile_for_hardware,
)
from src.optimization.controller import NoiseAwareController  # noqa: E402
from src.optimization.resource_optimizer import ResourceBudget  # noqa: E402

PILOT_DIR = PROJECT_ROOT / "results_v2" / "pilot"
CKPT_DIR = PILOT_DIR / "checkpoints"
LOG_DIR = PILOT_DIR / "logs"
for d in (PILOT_DIR, CKPT_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

PILOT_SEEDS = [42, 123]
PILOT_NOISE_RATES = [0.000, 0.005, 0.020, 0.050]
PILOT_DATASETS = [
    {"name": "breast_cancer", "n_qubits": 4},
    {"name": "moons", "n_qubits": 2},
]

CAND_DEPTHS = (1, 2, 4, 6)
CAND_ENTS = ("none", "linear", "circular")

EPOCHS = 25
BATCH_SIZE = 16
LR = 0.06
PATIENCE = 8

BUDGET = ResourceBudget(
    max_qubits=4,
    max_circuit_depth=35,
    max_cnot_gates=24,
    max_total_gates=100,
    max_trainable_parameters=80,
    D_max=35.0,
    G_max=24.0,
    P_max=80.0,
    lambda_g=0.15,
    lambda_d=0.10,
    lambda_r=0.20,
)

BASIS_GATES = ["rz", "sx", "x", "cx", "id"]
COUPLING_MAP = [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]]


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_classical_pilot() -> list[dict]:
    print("\n[1/5] Running Classical & Majority-Class Baselines...", flush=True)
    rows = []
    clfs = {
        "DummyMajority": lambda s: DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": lambda s: LogisticRegression(random_state=s, max_iter=500),
        "SVM_RBF": lambda s: SVC(kernel="rbf", probability=True, random_state=s),
        "RandomForest": lambda s: RandomForestClassifier(n_estimators=100, max_depth=5, random_state=s),
        "ParameterMatchedNN": lambda s: MLPClassifier(hidden_layer_sizes=(6,), max_iter=400, random_state=s),
        "StandardMLP": lambda s: MLPClassifier(hidden_layer_sizes=(32,), max_iter=400, random_state=s),
    }
    for ds in PILOT_DATASETS:
        for seed in PILOT_SEEDS:
            X_raw, y_raw, _ = load_raw_dataset(ds["name"], seed=seed)
            splits = prepare_stratified_splits(X_raw, y_raw, 0.60, 0.20, 0.20, seed=seed)
            proc = preprocess_features(splits, n_components=ds["n_qubits"], scale_to_quantum_angles=True)
            y_tr, y_va = proc["labels"]["train"], proc["labels"]["val"]

            for mode_key, mode_label in [("full", "Full_Features"), ("reduced", "Reduced_Features")]:
                X_tr, X_va = proc[mode_key]["train"], proc[mode_key]["val"]
                for m_name, m_fn in clfs.items():
                    clf = m_fn(seed)
                    t0 = time.perf_counter()
                    clf.fit(X_tr, y_tr)
                    tr_t = time.perf_counter() - t0
                    preds = clf.predict(X_va)
                    probs = clf.predict_proba(X_va)[:, 1] if hasattr(clf, "predict_proba") else preds.astype(float)
                    try:
                        auc = float(roc_auc_score(y_va, probs))
                    except ValueError:
                        auc = 0.5
                    rows.append({
                        "dataset": ds["name"],
                        "seed": seed,
                        "feature_space": mode_label,
                        "model": m_name,
                        "n_train": len(X_tr),
                        "n_val": len(X_va),
                        "val_accuracy": float(accuracy_score(y_va, preds)),
                        "val_balanced_accuracy": float(balanced_accuracy_score(y_va, preds)),
                        "val_macro_f1": float(f1_score(y_va, preds, average="macro", zero_division=0)),
                        "val_mcc": float(matthews_corrcoef(y_va, preds)),
                        "val_roc_auc": auc,
                        "train_time_s": tr_t,
                    })
    _save_csv(PILOT_DIR / "pilot_classical_baselines.csv", rows)
    print(f"  Saved {len(rows)} classical baseline rows.", flush=True)
    return rows


def run_bell_probe_pilot() -> list[dict]:
    print("\n[2/5] Running Bell-State Noise Probe Audit...", flush=True)
    rows = []
    for ch in ["depolarizing", "amplitude_damping", "phase_damping", "bit_flip"]:
        for p in PILOT_NOISE_RATES:
            for shots in [None, 1024, 4096]:
                res = run_bell_state_noise_probe(noise_model=ch, p_noise=p, shots=shots, seed=42)
                rows.append(res)
    _save_csv(PILOT_DIR / "pilot_bell_probe_results.csv", rows)
    print(f"  Saved {len(rows)} Bell probe evaluations.", flush=True)
    return rows


def run_quantum_and_controller_pilot() -> tuple[list[dict], list[dict], list[dict]]:
    print("\n[3/5] Training 12 Candidate Architectures & Running Controller Policies...", flush=True)
    candidate_rows = []
    policy_rows = []
    decision_rows = []
    ckpt_index: dict[tuple[str, int, str], Path] = {}

    for ds in PILOT_DATASETS:
        ds_name = ds["name"]
        n_q = ds["n_qubits"]

        for seed in PILOT_SEEDS:
            X_raw, y_raw, _ = load_raw_dataset(ds_name, seed=seed)
            splits = prepare_stratified_splits(X_raw, y_raw, 0.60, 0.20, 0.20, seed=seed)
            proc = preprocess_features(splits, n_components=n_q, scale_to_quantum_angles=True)

            X_tr, y_tr = proc["reduced"]["train"], proc["labels"]["train"]
            X_va, y_va = proc["reduced"]["val"], proc["labels"]["val"]

            ctrl = NoiseAwareController(budget=BUDGET)
            cands = ctrl.generate_candidate_space(n_qubits=n_q, depths=CAND_DEPTHS, entanglements=CAND_ENTS)

            # Train every candidate cleanly & save checkpoint
            trained_models: dict[str, NoiseAwareAdaptiveDRQ] = {}
            ideal_losses: dict[str, float] = {}
            t_train_all0 = time.perf_counter()

            for cand in cands:
                m = NoiseAwareAdaptiveDRQ(
                    n_qubits=n_q,
                    depth=cand.depth,
                    entanglement=cand.entanglement,
                    noise_rate=0.0,
                    noise_channel="none",
                    angle_scaling=1.0,
                    budget=BUDGET,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    learning_rate=LR,
                    patience=PATIENCE,
                    seed=seed,
                )
                m.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
                ckpt_path = m.save_checkpoint(CKPT_DIR / f"{ds_name}_seed{seed}_{cand.arch_id}.npz")
                ckpt_index[(ds_name, seed, cand.arch_id)] = ckpt_path
                trained_models[cand.arch_id] = m

                ev0 = m.evaluate(X_va, y_va)
                ideal_losses[cand.arch_id] = ev0["val_loss"]
                candidate_rows.append({
                    "dataset": ds_name,
                    "seed": seed,
                    "arch_id": cand.arch_id,
                    "depth": cand.depth,
                    "entanglement": cand.entanglement,
                    "cnot_gates": cand.cnot_gates,
                    "circuit_depth": cand.circuit_depth,
                    "trainable_parameters": m.resources["trainable_parameters"],
                    "noise_rate": 0.0,
                    "train_time_s": m.train_time,
                    "final_train_loss": m.history["train_loss"][-1],
                    "val_accuracy": ev0["accuracy"],
                    "val_balanced_accuracy": ev0["balanced_accuracy"],
                    "val_macro_f1": ev0["macro_f1"],
                    "val_mcc": ev0["mcc"],
                    "val_loss": ev0["val_loss"],
                })
                print(
                    f"  Trained {ds_name} s={seed} {cand.arch_id:11s} | "
                    f"train_loss={m.history['train_loss'][-1]:.3f} | "
                    f"val_acc={ev0['accuracy']:.3f} | F1={ev0['macro_f1']:.3f} | t={m.train_time:.2f}s",
                    flush=True,
                )

            cand_train_wall = time.perf_counter() - t_train_all0

            # Evaluate all candidates & run policies across noise rates
            for p in PILOT_NOISE_RATES:
                t_eval0 = time.perf_counter()
                noisy_metrics: dict[str, dict] = {}
                noisy_losses: dict[str, float] = {}

                for cand in cands:
                    ckpt = ckpt_index[(ds_name, seed, cand.arch_id)]
                    m_noisy = NoiseAwareAdaptiveDRQ.load_checkpoint(
                        ckpt, noise_rate=p, noise_channel="depolarizing" if p > 0 else "none"
                    )
                    ev_p = m_noisy.evaluate(X_va, y_va)
                    noisy_metrics[cand.arch_id] = ev_p
                    noisy_losses[cand.arch_id] = ev_p["val_loss"]

                    if p > 0.0:
                        candidate_rows.append({
                            "dataset": ds_name,
                            "seed": seed,
                            "arch_id": cand.arch_id,
                            "depth": cand.depth,
                            "entanglement": cand.entanglement,
                            "cnot_gates": cand.cnot_gates,
                            "circuit_depth": cand.circuit_depth,
                            "trainable_parameters": m_noisy.resources["trainable_parameters"],
                            "noise_rate": p,
                            "train_time_s": 0.0,
                            "final_train_loss": trained_models[cand.arch_id].history["train_loss"][-1],
                            "val_accuracy": ev_p["accuracy"],
                            "val_balanced_accuracy": ev_p["balanced_accuracy"],
                            "val_macro_f1": ev_p["macro_f1"],
                            "val_mcc": ev_p["mcc"],
                            "val_loss": ev_p["val_loss"],
                        })

                eval_overhead = time.perf_counter() - t_eval0

                # Fixed-depth baselines (linear entanglement)
                for L_fix in (1, 2, 4, 6):
                    aid = f"L{L_fix}_linear"
                    met = noisy_metrics[aid]
                    policy_rows.append({
                        "dataset": ds_name,
                        "seed": seed,
                        "noise_rate": p,
                        "policy": f"FixedDRQ_L{L_fix}",
                        "selected_arch_id": aid,
                        "depth_layers": L_fix,
                        "cnot_gates": met["cnot_gates"],
                        "circuit_depth": met["circuit_depth"],
                        "val_accuracy": met["accuracy"],
                        "val_balanced_accuracy": met["balanced_accuracy"],
                        "val_macro_f1": met["macro_f1"],
                        "val_mcc": met["mcc"],
                        "val_loss": met["val_loss"],
                        "selection_overhead_s": 0.0,
                    })

                # 5 Controller selection policies
                for pol in [
                    "objective_adaptive",
                    "rule_based",
                    "noise_unaware",
                    "resource_unaware",
                    "per_noise_val_tuned",
                ]:
                    ovh = 0.0 if pol == "rule_based" else eval_overhead
                    chosen, dlog = ctrl.select_architecture(
                        candidates=cands,
                        validation_losses=noisy_losses,
                        ideal_losses=ideal_losses,
                        p_eff=p,
                        policy=pol,
                        selection_overhead_s=ovh,
                    )
                    met = noisy_metrics[chosen.arch_id]
                    policy_rows.append({
                        "dataset": ds_name,
                        "seed": seed,
                        "noise_rate": p,
                        "policy": pol,
                        "selected_arch_id": chosen.arch_id,
                        "depth_layers": chosen.depth,
                        "cnot_gates": chosen.cnot_gates,
                        "circuit_depth": chosen.circuit_depth,
                        "val_accuracy": met["accuracy"],
                        "val_balanced_accuracy": met["balanced_accuracy"],
                        "val_macro_f1": met["macro_f1"],
                        "val_mcc": met["mcc"],
                        "val_loss": met["val_loss"],
                        "selection_overhead_s": dlog["selection_time_s"],
                    })
                    decision_rows.append({
                        "dataset": ds_name,
                        "seed": seed,
                        "noise_rate": p,
                        "policy": pol,
                        "selected_arch_id": chosen.arch_id,
                        "best_score": dlog["best_score"],
                        "n_candidates_evaluated": dlog["n_candidates_evaluated"],
                        "selection_time_s": dlog["selection_time_s"],
                        "justification": dlog["justification"],
                    })

            print(f"  Completed candidate + policy sweep for {ds_name} seed={seed} in {cand_train_wall:.2f}s", flush=True)

    _save_csv(PILOT_DIR / "pilot_candidate_results.csv", candidate_rows)
    _save_csv(PILOT_DIR / "pilot_policy_comparison.csv", policy_rows)
    _save_csv(PILOT_DIR / "pilot_architecture_decisions.csv", decision_rows)
    return candidate_rows, policy_rows, decision_rows


def run_hardware_inspired_pilot(policy_rows: list[dict]) -> list[dict]:
    print("\n[4/5] Running Checkpoint-Matched Hardware-Inspired Simulation...", flush=True)
    # Assumed representative superconducting transmon parameters (NOT timestamped calibration)
    noise_model = build_calibrated_noise_model(
        t1_us=50.0, t2_us=70.0,
        single_gate_ns=35.0, cnot_gate_ns=300.0,
        single_depol_p=0.0005, cnot_depol_p=0.0100,
        readout_error_p=0.0150, n_qubits=4,
    )
    hw_rows = []
    max_hw_samples = 40  # Pilot validation subset on identical samples for speed check

    for seed in PILOT_SEEDS:
        X_raw, y_raw, _ = load_raw_dataset("breast_cancer", seed=seed)
        splits = prepare_stratified_splits(X_raw, y_raw, 0.60, 0.20, 0.20, seed=seed)
        proc = preprocess_features(splits, n_components=4, scale_to_quantum_angles=True)
        X_va = proc["reduced"]["val"][:max_hw_samples]
        y_va = proc["labels"]["val"][:max_hw_samples]

        # Retrieve architecture chosen by objective_adaptive at p=0.020 for this seed
        obj_row = next(
            r for r in policy_rows
            if r["dataset"] == "breast_cancer" and r["seed"] == seed
            and r["noise_rate"] == 0.020 and r["policy"] == "objective_adaptive"
        )
        obj_arch = obj_row["selected_arch_id"]

        arch_map = [
            ("FixedDRQ_L4", "L4_linear"),
            ("FixedDRQ_L2", "L2_linear"),
            (f"ObjectiveAdaptive_{obj_arch}", obj_arch),
        ]

        for label, arch_id in arch_map:
            ckpt = CKPT_DIR / f"breast_cancer_seed{seed}_{arch_id}.npz"
            m_loaded = NoiseAwareAdaptiveDRQ.load_checkpoint(ckpt)
            weights_np = np.asarray(m_loaded.weights, dtype=float)
            mw_np = np.asarray(m_loaded.meas_weights, dtype=float)
            bias_val = float(m_loaded.bias)

            ideal_preds, hw_preds = [], []
            fidelities = []
            t0 = time.perf_counter()

            for idx, x in enumerate(X_va):
                qc_log = create_qiskit_drq_circuit(
                    features=x, weights=weights_np, n_qubits=4,
                    depth=m_loaded.depth, entanglement=m_loaded.entanglement, alpha=m_loaded.alpha,
                )
                qc_tr = transpile_for_hardware(
                    qc_log, basis_gates=BASIS_GATES, coupling_map=COUPLING_MAP,
                    optimization_level=2, seed=seed,
                )
                res_id = evaluate_hardware_calibrated_circuit(
                    qc_tr, noise_model=None, shots=1024, seed=seed + idx,
                    meas_weights=mw_np, bias=bias_val, logit_scale=m_loaded.logit_scale,
                    positive_on_nonnegative_z=True,
                )
                res_hw = evaluate_hardware_calibrated_circuit(
                    qc_tr, noise_model=noise_model, shots=1024, seed=seed + idx,
                    meas_weights=mw_np, bias=bias_val, logit_scale=m_loaded.logit_scale,
                    positive_on_nonnegative_z=True,
                )
                ideal_preds.append(res_id["predicted_class"])
                hw_preds.append(res_hw["predicted_class"])
                if idx < 5:
                    fidelities.append(compute_circuit_state_fidelity(qc_tr, noise_model=noise_model))

            elapsed = time.perf_counter() - t0
            ops = dict(qc_tr.count_ops())
            id_f1 = float(f1_score(y_va, ideal_preds, average="macro", zero_division=0))
            hw_f1 = float(f1_score(y_va, hw_preds, average="macro", zero_division=0))

            hw_rows.append({
                "dataset": "breast_cancer",
                "seed": seed,
                "model_label": label,
                "arch_id": arch_id,
                "n_samples": len(X_va),
                "shots": 1024,
                "ideal_aer_macro_f1": id_f1,
                "ideal_aer_bal_acc": float(balanced_accuracy_score(y_va, ideal_preds)),
                "hw_inspired_macro_f1": hw_f1,
                "hw_inspired_bal_acc": float(balanced_accuracy_score(y_va, hw_preds)),
                "f1_retention_ratio": hw_f1 / id_f1 if id_f1 > 0 else 0.0,
                "mean_state_fidelity": float(np.mean(fidelities)),
                "transpiled_depth": qc_tr.depth(),
                "transpiled_cx_count": ops.get("cx", 0),
                "simulation_label": "Hardware-inspired open-system Aer (assumed parameters)",
                "eval_time_s": elapsed,
            })

    _save_csv(PILOT_DIR / "pilot_hardware_inspired_results.csv", hw_rows)
    print(f"  Saved {len(hw_rows)} checkpoint-matched hardware-inspired rows.", flush=True)
    return hw_rows


def main():
    t_total0 = time.perf_counter()
    print("=" * 70)
    print("PHASE 13A — PILOT REVALIDATION CHECKPOINT")
    print("=" * 70)

    c_rows = run_classical_pilot()
    b_rows = run_bell_probe_pilot()
    cand_rows, pol_rows, dec_rows = run_quantum_and_controller_pilot()
    hw_rows = run_hardware_inspired_pilot(pol_rows)

    total_time = time.perf_counter() - t_total0
    budget_est = {
        "pilot_wall_time_s": round(total_time, 2),
        "pilot_seeds": len(PILOT_SEEDS),
        "pilot_datasets": len(PILOT_DATASETS),
        "estimated_full_10_seed_3_dataset_time_min": round((total_time / (len(PILOT_SEEDS) * len(PILOT_DATASETS))) * (10 * 3) / 60.0, 2),
        "test_split_accessed": False,
        "classical_rows": len(c_rows),
        "bell_probe_rows": len(b_rows),
        "candidate_rows": len(cand_rows),
        "policy_rows": len(pol_rows),
        "decision_rows": len(dec_rows),
        "hardware_inspired_rows": len(hw_rows),
    }
    (LOG_DIR / "pilot_execution_metadata.json").write_text(json.dumps(budget_est, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"PILOT COMPLETED IN {total_time:.2f}s | Est. full 10-seed 3-dataset runtime: {budget_est['estimated_full_10_seed_3_dataset_time_min']} min")
    print("=" * 70)


if __name__ == "__main__":
    main()
