"""
scripts/run_full_revalidation_v3_1.py
=====================================
Phase 13C — Final Corrected Protocol v3.1 Full 10-Seed Validation Benchmark
Writes exclusively to `results_v3_1/` while leaving `results/`, `results_v2/pilot/`,
and `results_v2/full/` intact. Keeps 20% Held-Out Test Split strictly LOCKED.

Implements:
  - Manifest-verified `.npz` weight reuse from v2/full & v2/pilot (Option B)
  - All 7 Classical Baselines (DummyMajority, LogisticRegression, SVM_RBF, RandomForest,
    CompactMLP, Tuned_RFF via train-only 5-fold CV, StandardMLP)
  - 12 Quantum Candidate Architectures (L in {1,2,4,6} x {none, linear, circular})
  - Non-redundant Quantum Policies (FixedDRQ_L1/2/4/6, NonEntanglingDRQ_Best, global_best_fixed,
    noise_unaware, rule_based, budget_constrained_val, unconstrained_val_tuned,
    objective_adaptive [known p], estimated_noise_adaptive [Bell-probe p_eff])
  - Multi-channel Noise Robustness (depolarizing, amplitude_damping, phase_damping, bit_flip)
  - Penalty Ablations (no_gate, no_depth, no_robustness, no_resource, unconstrained, noise_unaware)
  - Full-Validation-Split Hardware-Inspired Qiskit Aer evaluation across all 10 seeds
  - Full Computational Overhead decomposition (train vs eval vs selection vs inference)
"""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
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
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_circuits.adaptive_qnn import NoiseAwareAdaptiveDRQ  # noqa: E402
from src.adaptive_circuits.noise_aware_drq import run_bell_state_noise_probe  # noqa: E402
from src.classical_models.mlp import (  # noqa: E402
    build_classical_mlp,
    build_compact_mlp,
    count_mlp_trainable_params,
)
from src.classical_models.rff_baseline import RFFBaseline, tune_rff  # noqa: E402
from src.datasets import load_raw_dataset, prepare_stratified_splits, preprocess_features  # noqa: E402
from src.hardware_validation import (  # noqa: E402
    build_calibrated_noise_model,
    compute_circuit_state_fidelity,
    create_qiskit_drq_circuit,
    evaluate_hardware_calibrated_circuit,
    transpile_for_hardware,
)
from src.optimization.controller import NoiseAwareController  # noqa: E402
from src.optimization.resource_optimizer import (  # noqa: E402
    RESOURCE_ACCOUNTING_VERSION,
    ResourceBudget,
    compute_canonical_circuit_resources,
)

OUT_DIR = PROJECT_ROOT / "results_v3_1"
CKPT_DIR = OUT_DIR / "checkpoints"
SHARD_DIR = OUT_DIR / "shards"
LOG_DIR = OUT_DIR / "logs"

SEEDS = [42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512]
NOISE_RATES = [0.000, 0.001, 0.005, 0.010, 0.020, 0.050]
EXTRA_NOISE_CHANNELS = ("amplitude_damping", "phase_damping", "bit_flip")
EXTRA_NOISE_RATES = (0.005, 0.020, 0.050)

DATASETS = [
    {"name": "breast_cancer", "n_qubits": 4},
    {"name": "moons", "n_qubits": 2},
    {"name": "circles", "n_qubits": 2},
]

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
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _split_sha256(proc: dict) -> str:
    h = hashlib.sha256()
    for arr in (
        proc["reduced"]["train"],
        proc["labels"]["train"],
        proc["reduced"]["val"],
        proc["labels"]["val"],
    ):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _lookup_prior_train_time(ds_name: str, seed: int, arch_id: str) -> float:
    """Recover recorded training time for reused v2 checkpoints where available."""
    shard_p = PROJECT_ROOT / "results_v2" / "full" / "shards" / f"{ds_name}_seed{seed}.json"
    if shard_p.exists():
        data = json.loads(shard_p.read_text(encoding="utf-8"))
        for r in data.get("candidate_rows", []):
            if r.get("arch_id") == arch_id and float(r.get("noise_rate", -1)) == 0.0:
                return float(r.get("train_time_s", 0.0))
    pilot_csv = PROJECT_ROOT / "results_v2" / "pilot" / "pilot_candidate_results.csv"
    if pilot_csv.exists():
        with open(pilot_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["dataset"] == ds_name and int(r["seed"]) == seed and r["arch_id"] == arch_id and float(r["noise_rate"]) == 0.0:
                    return float(r["train_time_s"])
    return 0.0


def _verify_and_locate_compatible_ckpt(ds_name: str, seed: int, arch_id: str, n_q: int, depth: int, ent: str) -> Path | None:
    """Manifest-verified checkpoint lookup across v3.1, v2/full, and v2/pilot."""
    for candidate_dir in (
        CKPT_DIR,
        PROJECT_ROOT / "results_v2" / "full" / "checkpoints",
        PROJECT_ROOT / "results_v2" / "pilot" / "checkpoints",
    ):
        p = candidate_dir / f"{ds_name}_seed{seed}_{arch_id}.npz"
        jp = p.with_suffix(".json")
        if p.exists() and jp.exists():
            meta = json.loads(jp.read_text(encoding="utf-8"))
            if (
                int(meta.get("n_qubits", -1)) == n_q
                and int(meta.get("depth", -1)) == depth
                and meta.get("entanglement") == ent
                and float(meta.get("noise_rate", -1.0)) == 0.0
                and float(meta.get("alpha", -1.0)) == 1.0
                and int(meta.get("seed", -1)) == seed
            ):
                return p
    return None


def _build_policy_row(
    ds_name: str,
    seed: int,
    noise_channel: str,
    p: float,
    p_est_used: float,
    selection_mode: str,
    pol: str,
    aid: str,
    cand_depth: int,
    cand_ent: str,
    met: dict,
    cand_train_t: float,
    lib_train_t: float,
    noisy_eval_t: float,
    sel_t: float,
    bell_t: float,
    n_evaluated: int,
) -> dict:
    return {
        "dataset": ds_name,
        "seed": seed,
        "noise_channel": noise_channel,
        "noise_rate": float(p),
        "p_est_used": float(p_est_used),
        "selection_mode": selection_mode,
        "policy": pol,
        "selected_arch_id": aid,
        "depth_layers": int(cand_depth),
        "entanglement": cand_ent,
        "val_macro_f1": float(met["macro_f1"]),
        "val_balanced_accuracy": float(met["balanced_accuracy"]),
        "val_accuracy": float(met["accuracy"]),
        "val_precision": float(met["precision"]),
        "val_recall": float(met["recall"]),
        "val_mcc": float(met["mcc"]),
        "val_roc_auc": float(met["roc_auc"]),
        "val_loss": float(met["val_loss"]),
        "circuit_depth": int(met["circuit_depth"]),
        "cnot_gates": int(met["cnot_gates"]),
        "total_gates": int(met["total_gates"]),
        "trainable_parameters": int(met["trainable_parameters"]),
        "n_candidates_evaluated": int(n_evaluated),
        "cand_train_time_s": float(cand_train_t),
        "total_library_train_time_s": float(lib_train_t),
        "noisy_val_eval_time_s": float(noisy_eval_t),
        "selection_time_s": float(sel_t),
        "bell_probe_overhead_s": float(bell_t),
        "selected_inference_time_s": float(met["infer_time"]),
        "resource_accounting_version": RESOURCE_ACCOUNTING_VERSION,
    }


def run_dataset_seed(task: tuple[str, int, int]) -> str:
    """Execute complete v3.1 classical, quantum, policy, noise, and ablation worker for one (dataset, seed)."""
    ds_name, n_q, seed = task
    for _d in (OUT_DIR, CKPT_DIR, SHARD_DIR, LOG_DIR):
        _d.mkdir(parents=True, exist_ok=True)
    shard_path = SHARD_DIR / f"{ds_name}_seed{seed}.json"
    if shard_path.exists():
        return f"CACHED {ds_name} seed={seed}"

    t_job0 = time.perf_counter()
    X_raw, y_raw, _ = load_raw_dataset(ds_name, seed=seed)
    splits = prepare_stratified_splits(X_raw, y_raw, 0.60, 0.20, 0.20, seed=seed)
    proc = preprocess_features(splits, n_components=n_q, scale_to_quantum_angles=True)
    split_hash = _split_sha256(proc)
    y_tr, y_va = proc["labels"]["train"], proc["labels"]["val"]

    # 1. All 7 Classical Baselines
    classical_rows = []
    for mode_key, mode_label in [("full", "Full_Features"), ("reduced", "Reduced_Features")]:
        X_tr_c, X_va_c = proc[mode_key]["train"], proc[mode_key]["val"]
        d_in = int(X_tr_c.shape[1])

        t_rff0 = time.perf_counter()
        rff_search = tune_rff(X_tr_c, y_tr, n_components=50, n_trials=20)
        rff_model = RFFBaseline(
            n_components=50,
            gamma=float(rff_search["best_params"]["gamma"]),
            C=float(rff_search["best_params"]["C"]),
        )
        rff_tune_t = time.perf_counter() - t_rff0

        models = {
            "DummyMajority": (DummyClassifier(strategy="most_frequent"), 0, "none"),
            "LogisticRegression": (LogisticRegression(random_state=seed, max_iter=500), d_in + 1, "default_l2"),
            "CompactMLP": (build_compact_mlp(hidden_layer_sizes=(6,), max_iter=400, random_state=seed), count_mlp_trainable_params(d_in, (6,), 1), "fixed_hidden_6"),
            "RandomForest": (RandomForestClassifier(n_estimators=100, max_depth=5, random_state=seed), -1, "fixed_100trees_d5"),
            "SVM_RBF": (SVC(kernel="rbf", probability=True, random_state=seed), -1, "default_rbf"),
            "Tuned_RFF": (rff_model, 51, f"optuna_20trials_5fold_cv_{rff_tune_t:.2f}s"),
            "StandardMLP": (build_classical_mlp(d_in, hidden_layer_sizes=(32,), max_iter=400, random_state=seed), count_mlp_trainable_params(d_in, (32,), 1), "fixed_hidden_32"),
        }
        for m_name, (clf, n_params, tune_budget) in models.items():
            t0 = time.perf_counter()
            clf.fit(X_tr_c, y_tr)
            tr_t = time.perf_counter() - t0
            t_inf0 = time.perf_counter()
            preds = clf.predict(X_va_c)
            probs = clf.predict_proba(X_va_c)[:, 1] if hasattr(clf, "predict_proba") else preds.astype(float)
            inf_t = time.perf_counter() - t_inf0
            try:
                auc = float(roc_auc_score(y_va, probs))
            except ValueError:
                auc = 0.5
            classical_rows.append({
                "dataset": ds_name,
                "seed": seed,
                "split_sha256": split_hash,
                "feature_space": mode_label,
                "model": m_name,
                "trainable_parameters": n_params,
                "tuning_budget": tune_budget,
                "n_train": int(len(X_tr_c)),
                "n_val": int(len(X_va_c)),
                "val_accuracy": float(accuracy_score(y_va, preds)),
                "val_balanced_accuracy": float(balanced_accuracy_score(y_va, preds)),
                "val_precision": float(precision_score(y_va, preds, average="macro", zero_division=0)),
                "val_recall": float(recall_score(y_va, preds, average="macro", zero_division=0)),
                "val_macro_f1": float(f1_score(y_va, preds, average="macro", zero_division=0)),
                "val_mcc": float(matthews_corrcoef(y_va, preds)),
                "val_roc_auc": auc,
                "train_time_s": float(tr_t),
                "infer_time_s": float(inf_t),
            })

    # 2. Clean Training of all 12 Quantum Candidate Models (with manifest-verified reuse)
    X_tr, X_va = proc["reduced"]["train"], proc["reduced"]["val"]
    ctrl = NoiseAwareController(budget=BUDGET)
    cands = ctrl.generate_candidate_space(n_qubits=n_q)

    ckpt_map: dict[str, Path] = {}
    cand_train_times: dict[str, float] = {}
    cand_train_sources: dict[str, str] = {}
    ideal_losses: dict[str, float] = {}

    for cand in cands:
        dst_ckpt = CKPT_DIR / f"{ds_name}_seed{seed}_{cand.arch_id}.npz"
        src_ckpt = _verify_and_locate_compatible_ckpt(ds_name, seed, cand.arch_id, n_q, cand.depth, cand.entanglement)
        if src_ckpt is not None:
            m = NoiseAwareAdaptiveDRQ.load_checkpoint(src_ckpt, noise_rate=0.0, noise_channel="none")
            m.resources = compute_canonical_circuit_resources(n_q, cand.depth, cand.entanglement)
            tr_t = float(m.train_time) if float(m.train_time) > 0.0 else _lookup_prior_train_time(ds_name, seed, cand.arch_id)
            m.train_time = tr_t
            m.save_checkpoint(dst_ckpt)
            cand_train_sources[cand.arch_id] = f"verified_reused:{src_ckpt.parent.parent.name}"
            reused_msg = "REUSE"
        else:
            m = NoiseAwareAdaptiveDRQ(
                n_qubits=n_q, depth=cand.depth, entanglement=cand.entanglement,
                noise_rate=0.0, noise_channel="none", angle_scaling=1.0,
                budget=BUDGET, epochs=25, batch_size=16, learning_rate=0.06, patience=8, seed=seed,
            )
            m.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
            m.save_checkpoint(dst_ckpt)
            tr_t = float(m.train_time)
            cand_train_sources[cand.arch_id] = "trained_fresh_v3_1"
            reused_msg = "FRESH"

        ckpt_map[cand.arch_id] = dst_ckpt
        cand_train_times[cand.arch_id] = tr_t
        ev0 = m.evaluate(X_va, y_va)
        ideal_losses[cand.arch_id] = float(ev0["val_loss"])
        print(
            f"    [{ds_name} s={seed} {reused_msg}] {cand.arch_id:11s} F1={ev0['macro_f1']:.3f} loss={ev0['val_loss']:.3f} t={tr_t:.1f}s",
            flush=True,
        )

    lib_train_t = float(sum(cand_train_times.values()))
    cand_by_id = {c.arch_id: c for c in cands}
    feasible_cands = ctrl.filter_feasible_candidates(cands)
    feasible_ids = {c.arch_id for c in feasible_cands}

    # 3. Evaluate Candidate Library across Depolarizing Grid + Extra Noise Channels
    candidate_rows = []
    policy_rows = []
    ablation_rows = []
    noise_channel_rows = []

    depol_losses: dict[float, dict[str, float]] = {}
    depol_metrics: dict[float, dict[str, dict]] = {}
    depol_eval_times: dict[float, float] = {}
    bell_probe_cache: dict[tuple[str, float], dict] = {}

    def _get_bell(ch: str, p_val: float) -> dict:
        key = (ch, float(p_val))
        if key not in bell_probe_cache:
            bell_probe_cache[key] = run_bell_state_noise_probe(ch, float(p_val), shots=1024, seed=seed)
        return bell_probe_cache[key]

    for p in NOISE_RATES:
        ch = "none" if p == 0.0 else "depolarizing"
        t_ev0 = time.perf_counter()
        depol_losses[p] = {}
        depol_metrics[p] = {}
        for cand in cands:
            m_p = NoiseAwareAdaptiveDRQ.load_checkpoint(ckpt_map[cand.arch_id], noise_rate=p, noise_channel=ch)
            ev_p = m_p.evaluate(X_va, y_va)
            depol_metrics[p][cand.arch_id] = ev_p
            depol_losses[p][cand.arch_id] = float(ev_p["val_loss"])
            candidate_rows.append({
                "dataset": ds_name,
                "seed": seed,
                "arch_id": cand.arch_id,
                "depth": int(cand.depth),
                "entanglement": cand.entanglement,
                "cnot_gates": int(cand.cnot_gates),
                "circuit_depth": int(cand.circuit_depth),
                "total_gates": int(cand.total_gates),
                "trainable_parameters": int(cand.trainable_parameters),
                "feasible_proto_v3_1": bool(cand.arch_id in feasible_ids),
                "noise_channel": ch,
                "noise_rate": float(p),
                "weight_source": cand_train_sources[cand.arch_id],
                "train_time_s": float(cand_train_times[cand.arch_id]) if p == 0.0 else 0.0,
                "infer_time_s": float(ev_p["infer_time"]),
                "val_accuracy": float(ev_p["accuracy"]),
                "val_balanced_accuracy": float(ev_p["balanced_accuracy"]),
                "val_precision": float(ev_p["precision"]),
                "val_recall": float(ev_p["recall"]),
                "val_macro_f1": float(ev_p["macro_f1"]),
                "val_mcc": float(ev_p["mcc"]),
                "val_roc_auc": float(ev_p["roc_auc"]),
                "val_loss": float(ev_p["val_loss"]),
            })
        depol_eval_times[p] = time.perf_counter() - t_ev0

    global_best_cand, _ = ctrl.select_global_best_fixed(cands, depol_losses, respect_budget=True)
    non_ent_cands = [c for c in feasible_cands if c.entanglement == "none"]

    # Populate Depolarizing Policy Comparison + Penalty Ablations
    for p in NOISE_RATES:
        ch = "none" if p == 0.0 else "depolarizing"
        bell_res = _get_bell("depolarizing", p) if p > 0.0 else {"estimated_p_eff": 0.0, "probe_time_s": 0.0}
        p_est = float(bell_res["estimated_p_eff"])
        bell_t = float(bell_res["probe_time_s"])

        for L_fix in (1, 2, 4, 6):
            aid = f"L{L_fix}_linear"
            c_obj = cand_by_id[aid]
            policy_rows.append(_build_policy_row(
                ds_name, seed, ch, p, p, "fixed_baseline", f"FixedDRQ_L{L_fix}",
                aid, c_obj.depth, c_obj.entanglement, depol_metrics[p][aid],
                cand_train_times[aid], cand_train_times[aid], 0.0, 0.0, 0.0, 1,
            ))

        # Best non-entangling quantum baseline
        best_none = min(non_ent_cands, key=lambda c: (depol_losses[p][c.arch_id], c.circuit_depth))
        policy_rows.append(_build_policy_row(
            ds_name, seed, ch, p, p, "non_entangling_subset", "NonEntanglingDRQ_Best",
            best_none.arch_id, best_none.depth, best_none.entanglement, depol_metrics[p][best_none.arch_id],
            cand_train_times[best_none.arch_id], sum(cand_train_times[c.arch_id] for c in non_ent_cands),
            depol_eval_times[p] * (len(non_ent_cands) / len(cands)), 0.0, 0.0, len(non_ent_cands),
        ))

        # Global best fixed baseline across noise grid
        policy_rows.append(_build_policy_row(
            ds_name, seed, ch, p, p, "global_oracle_fixed", "global_best_fixed",
            global_best_cand.arch_id, global_best_cand.depth, global_best_cand.entanglement,
            depol_metrics[p][global_best_cand.arch_id],
            cand_train_times[global_best_cand.arch_id], lib_train_t, sum(depol_eval_times.values()),
            0.0, 0.0, len(feasible_cands),
        ))

        for pol in ("noise_unaware", "rule_based", "budget_constrained_val", "unconstrained_val_tuned", "objective_adaptive"):
            ovh = 0.0 if pol == "rule_based" else depol_eval_times[p]
            chosen, dlog = ctrl.select_architecture(
                cands, depol_losses[p], ideal_losses, p_eff=p, policy=pol, selection_overhead_s=ovh
            )
            sel_mode = (
                "rule_known_p" if pol == "rule_based"
                else ("noiseless_frozen" if pol == "noise_unaware" else "known_noise_selection")
            )
            row = _build_policy_row(
                ds_name, seed, ch, p, p, sel_mode, pol,
                chosen.arch_id, chosen.depth, chosen.entanglement, depol_metrics[p][chosen.arch_id],
                cand_train_times[chosen.arch_id],
                cand_train_times[chosen.arch_id] if pol == "rule_based" else lib_train_t,
                depol_eval_times[p] if pol not in ("rule_based", "noise_unaware") else 0.0,
                float(dlog["selection_time_s"]), 0.0, int(dlog["n_candidates_evaluated"]),
            )
            policy_rows.append(row)

        # Estimated-noise-driven selection using 1024-shot Bell ZZ probe p_eff
        ch_est, dlog_est = ctrl.select_architecture(
            cands, depol_losses[p], ideal_losses, p_eff=p_est, policy="objective_adaptive", selection_overhead_s=depol_eval_times[p]
        )
        policy_rows.append(_build_policy_row(
            ds_name, seed, ch, p, p_est, "estimated_noise_bell_probe", "estimated_noise_adaptive",
            ch_est.arch_id, ch_est.depth, ch_est.entanglement, depol_metrics[p][ch_est.arch_id],
            cand_train_times[ch_est.arch_id], lib_train_t, depol_eval_times[p],
            float(dlog_est["selection_time_s"]), bell_t, int(dlog_est["n_candidates_evaluated"]),
        ))

        # Task 7: Systematic Penalty Ablations on NoiseAwareController
        ablation_configs = [
            ("full_objective_adaptive", 0.15, 0.10, 0.20, "objective_adaptive"),
            ("ablation_no_gate_penalty", 0.00, 0.10, 0.20, "objective_adaptive"),
            ("ablation_no_depth_penalty", 0.15, 0.00, 0.20, "objective_adaptive"),
            ("ablation_no_robustness_penalty", 0.15, 0.10, 0.00, "objective_adaptive"),
            ("ablation_no_resource_penalties", 0.00, 0.00, 0.00, "budget_constrained_val"),
            ("ablation_unconstrained_budget", 0.00, 0.00, 0.00, "unconstrained_val_tuned"),
            ("ablation_noise_unaware", 0.15, 0.10, 0.20, "noise_unaware"),
        ]
        for ab_name, lg, ld, lr, ab_pol in ablation_configs:
            b_ab = ResourceBudget(
                max_qubits=4, max_circuit_depth=35, max_cnot_gates=24, max_total_gates=100,
                max_trainable_parameters=80, D_max=35.0, G_max=24.0, P_max=80.0,
                lambda_g=lg, lambda_d=ld, lambda_r=lr,
            )
            ctrl_ab = NoiseAwareController(budget=b_ab)
            c_ab, _ = ctrl_ab.select_architecture(cands, depol_losses[p], ideal_losses, p_eff=p, policy=ab_pol)
            met_ab = depol_metrics[p][c_ab.arch_id]
            ablation_rows.append({
                "dataset": ds_name,
                "seed": seed,
                "noise_rate": float(p),
                "ablation_variant": ab_name,
                "lambda_g": lg,
                "lambda_d": ld,
                "lambda_r": lr,
                "selected_arch_id": c_ab.arch_id,
                "depth_layers": int(c_ab.depth),
                "entanglement": c_ab.entanglement,
                "cnot_gates": int(met_ab["cnot_gates"]),
                "circuit_depth": int(met_ab["circuit_depth"]),
                "val_macro_f1": float(met_ab["macro_f1"]),
                "val_balanced_accuracy": float(met_ab["balanced_accuracy"]),
                "val_loss": float(met_ab["val_loss"]),
            })

    # 4. Multi-channel Noise Robustness Sweep (amplitude_damping, phase_damping, bit_flip)
    for ch in EXTRA_NOISE_CHANNELS:
        for p in EXTRA_NOISE_RATES:
            t_ev0 = time.perf_counter()
            ch_losses, ch_metrics = {}, {}
            for cand in cands:
                m_c = NoiseAwareAdaptiveDRQ.load_checkpoint(ckpt_map[cand.arch_id], noise_rate=p, noise_channel=ch)
                ev_c = m_c.evaluate(X_va, y_va)
                ch_metrics[cand.arch_id] = ev_c
                ch_losses[cand.arch_id] = float(ev_c["val_loss"])
            ev_t = time.perf_counter() - t_ev0
            bell_ch = _get_bell(ch, p)
            p_est_ch = float(bell_ch["estimated_p_eff"])
            bell_ch_t = float(bell_ch["probe_time_s"])

            noise_channel_rows.append(_build_policy_row(
                ds_name, seed, ch, p, p, "fixed_baseline", "FixedDRQ_L4",
                "L4_linear", 4, "linear", ch_metrics["L4_linear"],
                cand_train_times["L4_linear"], cand_train_times["L4_linear"], 0.0, 0.0, 0.0, 1,
            ))
            best_none = min(non_ent_cands, key=lambda c: (ch_losses[c.arch_id], c.circuit_depth))
            noise_channel_rows.append(_build_policy_row(
                ds_name, seed, ch, p, p, "non_entangling_subset", "NonEntanglingDRQ_Best",
                best_none.arch_id, best_none.depth, best_none.entanglement, ch_metrics[best_none.arch_id],
                cand_train_times[best_none.arch_id], sum(cand_train_times[c.arch_id] for c in non_ent_cands),
                ev_t * (len(non_ent_cands) / len(cands)), 0.0, 0.0, len(non_ent_cands),
            ))
            for pol, p_arg, mode_lbl, b_ovh in [
                ("rule_based", p, "rule_known_p", 0.0),
                ("rule_based", p_est_ch, "estimated_noise_bell_probe", bell_ch_t),
                ("budget_constrained_val", p, "known_noise_selection", 0.0),
                ("objective_adaptive", p, "known_noise_selection", 0.0),
                ("objective_adaptive", p_est_ch, "estimated_noise_bell_probe", bell_ch_t),
            ]:
                p_name = "estimated_rule_based" if (pol == "rule_based" and mode_lbl == "estimated_noise_bell_probe") else (
                    "estimated_noise_adaptive" if (pol == "objective_adaptive" and mode_lbl == "estimated_noise_bell_probe") else pol
                )
                sel_c, d_lg = ctrl.select_architecture(
                    cands, ch_losses, ideal_losses, p_eff=p_arg, policy=pol, selection_overhead_s=0.0 if pol == "rule_based" else ev_t
                )
                noise_channel_rows.append(_build_policy_row(
                    ds_name, seed, ch, p, p_arg, mode_lbl, p_name,
                    sel_c.arch_id, sel_c.depth, sel_c.entanglement, ch_metrics[sel_c.arch_id],
                    cand_train_times[sel_c.arch_id], cand_train_times[sel_c.arch_id] if pol == "rule_based" else lib_train_t,
                    0.0 if pol == "rule_based" else ev_t, float(d_lg["selection_time_s"]), b_ovh, int(d_lg["n_candidates_evaluated"]),
                ))

    wall_t = time.perf_counter() - t_job0
    payload = {
        "protocol_version": "3.1-phase13c",
        "dataset": ds_name,
        "seed": seed,
        "split_sha256": split_hash,
        "wall_time_s": round(wall_t, 3),
        "classical_rows": classical_rows,
        "candidate_rows": candidate_rows,
        "policy_rows": policy_rows,
        "ablation_rows": ablation_rows,
        "noise_channel_rows": noise_channel_rows,
    }
    tmp = shard_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(shard_path)
    return f"DONE {ds_name} seed={seed} in {wall_t:.1f}s"


def _run_hw_seed_worker(args: tuple[int, str]) -> list[dict]:
    """Run full-validation-split Checkpoint-Matched Hardware-Inspired Aer Evaluation for one Breast Cancer seed."""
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
    X_va, y_va = proc["reduced"]["val"], proc["labels"]["val"]

    rows = []
    for label, arch_id in [("FixedDRQ_L4", "L4_linear"), ("FixedDRQ_L2", "L2_linear"), (f"ObjectiveAdaptive_{obj_arch}", obj_arch)]:
        ckpt = CKPT_DIR / f"breast_cancer_seed{seed}_{arch_id}.npz"
        m_loaded = NoiseAwareAdaptiveDRQ.load_checkpoint(ckpt)
        weights_np = np.asarray(m_loaded.weights, dtype=float)
        mw_np = np.asarray(m_loaded.meas_weights, dtype=float)
        bias_val = float(m_loaded.bias)

        ideal_preds, hw_preds, fidelities = [], [], []
        t0 = time.perf_counter()
        last_tr = None
        for idx, x in enumerate(X_va):
            qc_log = create_qiskit_drq_circuit(x, weights_np, n_qubits=4, depth=m_loaded.depth, entanglement=m_loaded.entanglement, alpha=m_loaded.alpha)
            qc_tr = transpile_for_hardware(qc_log, basis_gates=BASIS_GATES, coupling_map=COUPLING_MAP, optimization_level=2, seed=seed)
            last_tr = qc_tr
            r_id = evaluate_hardware_calibrated_circuit(qc_tr, None, 1024, seed + idx, mw_np, bias_val, m_loaded.logit_scale, True)
            r_hw = evaluate_hardware_calibrated_circuit(qc_tr, noise_model, 1024, seed + idx, mw_np, bias_val, m_loaded.logit_scale, True)
            ideal_preds.append(r_id["predicted_class"])
            hw_preds.append(r_hw["predicted_class"])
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
            "simulation_label": "Hardware-inspired open-system Aer (assumed transmon parameters; NOT physical hardware)",
            "eval_time_s": float(elapsed),
        })
    return rows


def main() -> None:
    if "--confirm-run" not in sys.argv:
        print("DRY CHECK ONLY: Pass --confirm-run ONLY after explicit researcher approval.")
        return

    t_total0 = time.perf_counter()
    for _d in (OUT_DIR, CKPT_DIR, SHARD_DIR, LOG_DIR):
        _d.mkdir(parents=True, exist_ok=True)

    print("=" * 72, flush=True)
    print(f"PHASE 13C — FULL v3.1 BENCHMARK (workers={MAX_WORKERS}, Option B, TEST LOCKED)", flush=True)
    print("=" * 72, flush=True)

    print("\n[1/4] Running Bell-State Probe Grid (72 configs)...", flush=True)
    bell_rows = []
    for ch in ("depolarizing", "amplitude_damping", "phase_damping", "bit_flip"):
        for p in NOISE_RATES:
            for sh in (None, 1024, 4096):
                bell_rows.append(run_bell_state_noise_probe(ch, p, shots=sh, seed=42))
    _save_csv(OUT_DIR / "full_bell_probe_results_v3_1.csv", bell_rows)
    print(f"  Saved {len(bell_rows)} Bell probe rows.", flush=True)

    tasks = [(d["name"], d["n_qubits"], s) for d in DATASETS for s in SEEDS]
    print(f"\n[2/4] Launching {len(tasks)} (dataset, seed) validation jobs...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = {pool.submit(run_dataset_seed, t): t for t in tasks}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            msg = fut.result()
            print(f"  [{done:02d}/{len(tasks)}] {msg} (elapsed={(time.perf_counter() - t_total0)/60.0:.1f} min)", flush=True)

    print("\n[3/4] Aggregating deterministic v3.1 CSVs...", flush=True)
    c_rows, cand_rows, p_rows, ab_rows, nc_rows = [], [], [], [], []
    shard_times = []
    for d in DATASETS:
        for s in SEEDS:
            payload = json.loads((SHARD_DIR / f"{d['name']}_seed{s}.json").read_text(encoding="utf-8"))
            c_rows.extend(payload["classical_rows"])
            cand_rows.extend(payload["candidate_rows"])
            p_rows.extend(payload["policy_rows"])
            ab_rows.extend(payload["ablation_rows"])
            nc_rows.extend(payload["noise_channel_rows"])
            shard_times.append({"dataset": d["name"], "seed": s, "wall_time_s": payload["wall_time_s"]})

    _save_csv(OUT_DIR / "full_classical_baselines_v3_1.csv", c_rows)
    _save_csv(OUT_DIR / "full_candidate_results_v3_1.csv", cand_rows)
    _save_csv(OUT_DIR / "full_policy_comparison_v3_1.csv", p_rows)
    _save_csv(OUT_DIR / "full_ablation_studies_v3_1.csv", ab_rows)
    _save_csv(OUT_DIR / "full_noise_channel_robustness_v3_1.csv", nc_rows)

    print("\n[4/4] Running Hardware-Inspired Aer Evaluation across all 10 Breast Cancer seeds...", flush=True)
    hw_tasks = []
    for s in SEEDS:
        obj_row = next(
            r for r in p_rows
            if r["dataset"] == "breast_cancer" and r["seed"] == s and abs(r["noise_rate"] - 0.020) < 1e-9 and r["policy"] == "objective_adaptive"
        )
        hw_tasks.append((s, obj_row["selected_arch_id"]))

    hw_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for res in pool.map(_run_hw_seed_worker, hw_tasks):
            hw_rows.extend(res)
    _save_csv(OUT_DIR / "full_hardware_inspired_v3_1.csv", hw_rows)

    total_wall = time.perf_counter() - t_total0
    meta = {
        "protocol_version": "3.1-phase13c",
        "resource_accounting_version": RESOURCE_ACCOUNTING_VERSION,
        "total_wall_time_s": round(total_wall, 2),
        "total_wall_time_min": round(total_wall / 60.0, 2),
        "test_split_accessed": False,
        "seeds": SEEDS,
        "datasets": [d["name"] for d in DATASETS],
        "noise_rates": NOISE_RATES,
        "extra_noise_channels": list(EXTRA_NOISE_CHANNELS),
        "row_counts": {
            "bell_probe": len(bell_rows),
            "classical": len(c_rows),
            "candidates": len(cand_rows),
            "policy_comparison": len(p_rows),
            "ablations": len(ab_rows),
            "noise_channels": len(nc_rows),
            "hardware_inspired": len(hw_rows),
        },
        "shard_runtimes": shard_times,
    }
    (LOG_DIR / "v3_1_execution_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nCOMPLETED v3.1 FULL BENCHMARK IN {total_wall/60.0:.2f} min ({total_wall:.1f}s)", flush=True)


if __name__ == "__main__":
    for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_env, "1")
    main()
