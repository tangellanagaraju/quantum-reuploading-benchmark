"""
scripts/run_full_revalidation_v2.py
===================================
Phase 13A — Full 10-Seed, 3-Dataset Validation Sweep (Protocol v3.0)
Author: Tangella Nagaraju
Project: NA-ADR-HQNN Research

Writes exclusively to `results_v2/full/` — original `results/` and `results_v2/pilot/`
are NEVER modified.
20% Held-Out Test Split remains strictly LOCKED (`test_split_accessed = False`).

Covers:
  1. 10 seeds: [42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512]
  2. 3 datasets: breast_cancer (4q), moons (2q), circles (2q)
  3. 6 depolarizing noise rates: [0.000, 0.001, 0.005, 0.010, 0.020, 0.050]
  4. 6 classical baselines (Full & PCA-Reduced features)
  5. 12 candidate quantum DRQ models trained independently per (dataset, seed)
  6. 9 quantum policies (FixedDRQ_L1/L2/L4/L6 + 5 NoiseAwareController policies)
  7. Full Bell-state parity probe across 4 channels x 6 noise rates x {None, 1024, 4096} shots
  8. Full-validation-split Checkpoint-Matched Hardware-Inspired Aer evaluation across 10 seeds
"""

from __future__ import annotations

import concurrent.futures
import csv
import json
import os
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

FULL_DIR = PROJECT_ROOT / "results_v2" / "full"
CKPT_DIR = FULL_DIR / "checkpoints"
SHARD_DIR = FULL_DIR / "shards"
LOG_DIR = FULL_DIR / "logs"
for _d in (FULL_DIR, CKPT_DIR, SHARD_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

FULL_SEEDS = [42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512]
FULL_NOISE_RATES = [0.000, 0.001, 0.005, 0.010, 0.020, 0.050]
FULL_DATASETS = [
    {"name": "breast_cancer", "n_qubits": 4},
    {"name": "moons", "n_qubits": 2},
    {"name": "circles", "n_qubits": 2},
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
MAX_WORKERS = 3


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _run_dataset_seed_worker(task: tuple[str, int, int]) -> str:
    """Execute classical baselines, 12 candidate trainings, and 9 policies for one (dataset, seed)."""
    ds_name, n_q, seed = task
    shard_path = SHARD_DIR / f"{ds_name}_seed{seed}.json"
    if shard_path.exists():
        return f"CACHED {ds_name} seed={seed}"

    t_job0 = time.perf_counter()
    X_raw, y_raw, _ = load_raw_dataset(ds_name, seed=seed)
    splits = prepare_stratified_splits(X_raw, y_raw, 0.60, 0.20, 0.20, seed=seed)
    proc = preprocess_features(splits, n_components=n_q, scale_to_quantum_angles=True)

    y_tr, y_va = proc["labels"]["train"], proc["labels"]["val"]

    # 1. Classical & Majority Baselines (strictly train/val)
    classical_rows = []
    clfs = {
        "DummyMajority": lambda s: DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": lambda s: LogisticRegression(random_state=s, max_iter=500),
        "SVM_RBF": lambda s: SVC(kernel="rbf", probability=True, random_state=s),
        "RandomForest": lambda s: RandomForestClassifier(n_estimators=100, max_depth=5, random_state=s),
        "ParameterMatchedNN": lambda s: MLPClassifier(hidden_layer_sizes=(6,), max_iter=400, random_state=s),
        "StandardMLP": lambda s: MLPClassifier(hidden_layer_sizes=(32,), max_iter=400, random_state=s),
    }
    for mode_key, mode_label in [("full", "Full_Features"), ("reduced", "Reduced_Features")]:
        X_tr_c, X_va_c = proc[mode_key]["train"], proc[mode_key]["val"]
        for m_name, m_fn in clfs.items():
            clf = m_fn(seed)
            t0 = time.perf_counter()
            clf.fit(X_tr_c, y_tr)
            tr_t = time.perf_counter() - t0
            preds = clf.predict(X_va_c)
            probs = clf.predict_proba(X_va_c)[:, 1] if hasattr(clf, "predict_proba") else preds.astype(float)
            try:
                auc = float(roc_auc_score(y_va, probs))
            except ValueError:
                auc = 0.5
            classical_rows.append({
                "dataset": ds_name,
                "seed": seed,
                "feature_space": mode_label,
                "model": m_name,
                "n_train": int(len(X_tr_c)),
                "n_val": int(len(X_va_c)),
                "val_accuracy": float(accuracy_score(y_va, preds)),
                "val_balanced_accuracy": float(balanced_accuracy_score(y_va, preds)),
                "val_macro_f1": float(f1_score(y_va, preds, average="macro", zero_division=0)),
                "val_mcc": float(matthews_corrcoef(y_va, preds)),
                "val_roc_auc": auc,
                "train_time_s": float(tr_t),
            })

    # 2. Train all 12 candidate architectures independently on X_tr, validate on X_va
    X_tr, X_va = proc["reduced"]["train"], proc["reduced"]["val"]
    ctrl = NoiseAwareController(budget=BUDGET)
    cands = ctrl.generate_candidate_space(n_qubits=n_q, depths=CAND_DEPTHS, entanglements=CAND_ENTS)

    candidate_rows = []
    policy_rows = []
    decision_rows = []
    ckpt_index: dict[str, Path] = {}
    ideal_losses: dict[str, float] = {}
    final_train_losses: dict[str, float] = {}

    for cand in cands:
        ckpt_path = CKPT_DIR / f"{ds_name}_seed{seed}_{cand.arch_id}.npz"
        if ckpt_path.exists():
            m = NoiseAwareAdaptiveDRQ.load_checkpoint(ckpt_path, noise_rate=0.0, noise_channel="none")
            ev0 = m.evaluate(X_va, y_va)
            tr_loss = float(m.history["train_loss"][-1]) if m.history.get("train_loss") else float(ev0["val_loss"])
        else:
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
            m.save_checkpoint(ckpt_path)
            ev0 = m.evaluate(X_va, y_va)
            tr_loss = float(m.history["train_loss"][-1])
            print(
                f"    [{ds_name} s={seed}] {cand.arch_id:11s} "
                f"F1={ev0['macro_f1']:.3f} loss={ev0['val_loss']:.3f} t={m.train_time:.1f}s",
                flush=True,
            )

        ckpt_index[cand.arch_id] = ckpt_path
        ideal_losses[cand.arch_id] = float(ev0["val_loss"])
        final_train_losses[cand.arch_id] = tr_loss

        candidate_rows.append({
            "dataset": ds_name,
            "seed": seed,
            "arch_id": cand.arch_id,
            "depth": int(cand.depth),
            "entanglement": cand.entanglement,
            "cnot_gates": int(cand.cnot_gates),
            "circuit_depth": int(cand.circuit_depth),
            "trainable_parameters": int(m.resources["trainable_parameters"]),
            "noise_rate": 0.0,
            "train_time_s": float(getattr(m, "train_time", 0.0)),
            "final_train_loss": tr_loss,
            "val_accuracy": float(ev0["accuracy"]),
            "val_balanced_accuracy": float(ev0["balanced_accuracy"]),
            "val_macro_f1": float(ev0["macro_f1"]),
            "val_mcc": float(ev0["mcc"]),
            "val_loss": float(ev0["val_loss"]),
        })

    # 3. Noise sweep across all 6 noise rates + 9 policies
    for p in FULL_NOISE_RATES:
        t_eval0 = time.perf_counter()
        noisy_metrics: dict[str, dict] = {}
        noisy_losses: dict[str, float] = {}

        for cand in cands:
            m_noisy = NoiseAwareAdaptiveDRQ.load_checkpoint(
                ckpt_index[cand.arch_id],
                noise_rate=p,
                noise_channel="depolarizing" if p > 0.0 else "none",
            )
            ev_p = m_noisy.evaluate(X_va, y_va)
            noisy_metrics[cand.arch_id] = ev_p
            noisy_losses[cand.arch_id] = float(ev_p["val_loss"])

            if p > 0.0:
                candidate_rows.append({
                    "dataset": ds_name,
                    "seed": seed,
                    "arch_id": cand.arch_id,
                    "depth": int(cand.depth),
                    "entanglement": cand.entanglement,
                    "cnot_gates": int(cand.cnot_gates),
                    "circuit_depth": int(cand.circuit_depth),
                    "trainable_parameters": int(m_noisy.resources["trainable_parameters"]),
                    "noise_rate": float(p),
                    "train_time_s": 0.0,
                    "final_train_loss": final_train_losses[cand.arch_id],
                    "val_accuracy": float(ev_p["accuracy"]),
                    "val_balanced_accuracy": float(ev_p["balanced_accuracy"]),
                    "val_macro_f1": float(ev_p["macro_f1"]),
                    "val_mcc": float(ev_p["mcc"]),
                    "val_loss": float(ev_p["val_loss"]),
                })

        eval_overhead = time.perf_counter() - t_eval0

        for L_fix in (1, 2, 4, 6):
            aid = f"L{L_fix}_linear"
            met = noisy_metrics[aid]
            policy_rows.append({
                "dataset": ds_name,
                "seed": seed,
                "noise_rate": float(p),
                "policy": f"FixedDRQ_L{L_fix}",
                "selected_arch_id": aid,
                "depth_layers": int(L_fix),
                "cnot_gates": int(met["cnot_gates"]),
                "circuit_depth": int(met["circuit_depth"]),
                "val_accuracy": float(met["accuracy"]),
                "val_balanced_accuracy": float(met["balanced_accuracy"]),
                "val_macro_f1": float(met["macro_f1"]),
                "val_mcc": float(met["mcc"]),
                "val_loss": float(met["val_loss"]),
                "selection_overhead_s": 0.0,
            })

        for pol in [
            "objective_adaptive",
            "rule_based",
            "noise_unaware",
            "resource_unaware",
            "per_noise_val_tuned",
        ]:
            ovh = 0.0 if pol == "rule_based" else float(eval_overhead)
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
                "noise_rate": float(p),
                "policy": pol,
                "selected_arch_id": chosen.arch_id,
                "depth_layers": int(chosen.depth),
                "cnot_gates": int(chosen.cnot_gates),
                "circuit_depth": int(chosen.circuit_depth),
                "val_accuracy": float(met["accuracy"]),
                "val_balanced_accuracy": float(met["balanced_accuracy"]),
                "val_macro_f1": float(met["macro_f1"]),
                "val_mcc": float(met["mcc"]),
                "val_loss": float(met["val_loss"]),
                "selection_overhead_s": float(dlog["selection_time_s"]),
            })
            decision_rows.append({
                "dataset": ds_name,
                "seed": seed,
                "noise_rate": float(p),
                "policy": pol,
                "selected_arch_id": chosen.arch_id,
                "best_score": float(dlog["best_score"]),
                "n_candidates_evaluated": int(dlog["n_candidates_evaluated"]),
                "selection_time_s": float(dlog["selection_time_s"]),
                "justification": dlog["justification"],
            })

    job_wall = time.perf_counter() - t_job0
    payload = {
        "dataset": ds_name,
        "seed": seed,
        "wall_time_s": round(job_wall, 3),
        "classical_rows": classical_rows,
        "candidate_rows": candidate_rows,
        "policy_rows": policy_rows,
        "decision_rows": decision_rows,
    }
    tmp_path = shard_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    tmp_path.replace(shard_path)
    return f"DONE {ds_name} seed={seed} in {job_wall:.1f}s"


def _run_hw_seed_worker(args: tuple[int, str]) -> list[dict]:
    """Run full-validation-split hardware-inspired Aer simulation for one Breast Cancer seed."""
    seed, obj_arch = args
    noise_model = build_calibrated_noise_model(
        t1_us=50.0, t2_us=70.0,
        single_gate_ns=35.0, cnot_gate_ns=300.0,
        single_depol_p=0.0005, cnot_depol_p=0.0100,
        readout_error_p=0.0150, n_qubits=4,
    )
    X_raw, y_raw, _ = load_raw_dataset("breast_cancer", seed=seed)
    splits = prepare_stratified_splits(X_raw, y_raw, 0.60, 0.20, 0.20, seed=seed)
    proc = preprocess_features(splits, n_components=4, scale_to_quantum_angles=True)
    X_va = proc["reduced"]["val"]
    y_va = proc["labels"]["val"]

    arch_map = [
        ("FixedDRQ_L4", "L4_linear"),
        ("FixedDRQ_L2", "L2_linear"),
        (f"ObjectiveAdaptive_{obj_arch}", obj_arch),
    ]
    rows = []
    for label, arch_id in arch_map:
        ckpt = CKPT_DIR / f"breast_cancer_seed{seed}_{arch_id}.npz"
        m_loaded = NoiseAwareAdaptiveDRQ.load_checkpoint(ckpt)
        weights_np = np.asarray(m_loaded.weights, dtype=float)
        mw_np = np.asarray(m_loaded.meas_weights, dtype=float)
        bias_val = float(m_loaded.bias)

        ideal_preds, hw_preds, fidelities = [], [], []
        t0 = time.perf_counter()
        last_tr = None
        for idx, x in enumerate(X_va):
            qc_log = create_qiskit_drq_circuit(
                features=x, weights=weights_np, n_qubits=4,
                depth=m_loaded.depth, entanglement=m_loaded.entanglement, alpha=m_loaded.alpha,
            )
            qc_tr = transpile_for_hardware(
                qc_log, basis_gates=BASIS_GATES, coupling_map=COUPLING_MAP,
                optimization_level=2, seed=seed,
            )
            last_tr = qc_tr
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
            if idx < 20:
                fidelities.append(compute_circuit_state_fidelity(qc_tr, noise_model=noise_model))

        elapsed = time.perf_counter() - t0
        ops = dict(last_tr.count_ops())
        id_f1 = float(f1_score(y_va, ideal_preds, average="macro", zero_division=0))
        hw_f1 = float(f1_score(y_va, hw_preds, average="macro", zero_division=0))
        rows.append({
            "dataset": "breast_cancer",
            "seed": int(seed),
            "model_label": label,
            "arch_id": arch_id,
            "n_samples": int(len(X_va)),
            "shots": 1024,
            "ideal_aer_macro_f1": id_f1,
            "ideal_aer_bal_acc": float(balanced_accuracy_score(y_va, ideal_preds)),
            "hw_inspired_macro_f1": hw_f1,
            "hw_inspired_bal_acc": float(balanced_accuracy_score(y_va, hw_preds)),
            "f1_retention_ratio": float(hw_f1 / id_f1) if id_f1 > 0 else 0.0,
            "mean_state_fidelity": float(np.mean(fidelities)),
            "transpiled_depth": int(last_tr.depth()),
            "transpiled_cx_count": int(ops.get("cx", 0)),
            "simulation_label": "Hardware-inspired open-system Aer (assumed parameters)",
            "eval_time_s": float(elapsed),
        })
    return rows


def run_bell_probe_full() -> list[dict]:
    print("\n[1/4] Running Full Bell-State Noise Probe Grid (72 configs)...", flush=True)
    rows = []
    for ch in ["depolarizing", "amplitude_damping", "phase_damping", "bit_flip"]:
        for p in FULL_NOISE_RATES:
            for shots in [None, 1024, 4096]:
                rows.append(run_bell_state_noise_probe(noise_model=ch, p_noise=p, shots=shots, seed=42))
    _save_csv(FULL_DIR / "full_bell_probe_results.csv", rows)
    print(f"  Saved {len(rows)} Bell probe rows.", flush=True)
    return rows


def main() -> None:
    t_total0 = time.perf_counter()
    print("=" * 72, flush=True)
    print(f"PHASE 13A — FULL 10-SEED 3-DATASET SWEEP (workers={MAX_WORKERS}, TEST LOCKED)", flush=True)
    print("=" * 72, flush=True)

    bell_rows = run_bell_probe_full()

    # Order slow breast_cancer jobs first so worker load balances smoothly
    tasks = [(ds["name"], ds["n_qubits"], seed) for ds in FULL_DATASETS for seed in FULL_SEEDS]
    print(f"\n[2/4] Launching {len(tasks)} (dataset, seed) validation jobs...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        future_map = {pool.submit(_run_dataset_seed_worker, t): t for t in tasks}
        done_count = 0
        for fut in concurrent.futures.as_completed(future_map):
            done_count += 1
            msg = fut.result()
            elapsed = (time.perf_counter() - t_total0) / 60.0
            print(f"  [{done_count:02d}/{len(tasks)}] {msg} (elapsed={elapsed:.1f} min)", flush=True)

    print("\n[3/4] Aggregating deterministic shards into full CSVs...", flush=True)
    classical_rows, candidate_rows, policy_rows, decision_rows = [], [], [], []
    shard_times = []
    for ds in FULL_DATASETS:
        for seed in FULL_SEEDS:
            payload = json.loads((SHARD_DIR / f"{ds['name']}_seed{seed}.json").read_text(encoding="utf-8"))
            classical_rows.extend(payload["classical_rows"])
            candidate_rows.extend(payload["candidate_rows"])
            policy_rows.extend(payload["policy_rows"])
            decision_rows.extend(payload["decision_rows"])
            shard_times.append({"dataset": ds["name"], "seed": seed, "wall_time_s": payload["wall_time_s"]})

    _save_csv(FULL_DIR / "full_classical_baselines.csv", classical_rows)
    _save_csv(FULL_DIR / "full_candidate_results.csv", candidate_rows)
    _save_csv(FULL_DIR / "full_policy_comparison.csv", policy_rows)
    _save_csv(FULL_DIR / "full_architecture_decisions.csv", decision_rows)

    print("\n[4/4] Running Full-Validation Hardware-Inspired Aer Evaluation across all 10 seeds...", flush=True)
    hw_tasks = []
    for seed in FULL_SEEDS:
        obj_row = next(
            r for r in policy_rows
            if r["dataset"] == "breast_cancer" and r["seed"] == seed
            and r["noise_rate"] == 0.020 and r["policy"] == "objective_adaptive"
        )
        hw_tasks.append((seed, obj_row["selected_arch_id"]))

    hw_rows: list[dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for res_list in pool.map(_run_hw_seed_worker, hw_tasks):
            hw_rows.extend(res_list)
    _save_csv(FULL_DIR / "full_hardware_inspired_results.csv", hw_rows)

    total_wall = time.perf_counter() - t_total0
    meta = {
        "protocol_version": "3.0-full-validation",
        "total_wall_time_s": round(total_wall, 2),
        "total_wall_time_min": round(total_wall / 60.0, 2),
        "max_workers": MAX_WORKERS,
        "n_seeds": len(FULL_SEEDS),
        "seeds": FULL_SEEDS,
        "datasets": [d["name"] for d in FULL_DATASETS],
        "noise_rates": FULL_NOISE_RATES,
        "test_split_accessed": False,
        "classical_rows": len(classical_rows),
        "bell_probe_rows": len(bell_rows),
        "candidate_rows": len(candidate_rows),
        "policy_rows": len(policy_rows),
        "decision_rows": len(decision_rows),
        "hardware_inspired_rows": len(hw_rows),
        "shard_runtimes": shard_times,
    }
    (LOG_DIR / "full_execution_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n" + "=" * 72, flush=True)
    print(f"FULL 10-SEED VALIDATION COMPLETED IN {total_wall / 60.0:.2f} min ({total_wall:.1f}s)", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_env_var, "1")
    main()
