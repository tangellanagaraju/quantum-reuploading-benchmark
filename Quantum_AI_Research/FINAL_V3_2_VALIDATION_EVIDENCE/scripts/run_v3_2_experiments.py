"""
scripts/run_v3_2_experiments.py
==============================
Protocol v3.2 Validation Execution Runner (Stages A, B, C, and Aer Stage D).
- Requires explicit `--confirm-run`.
- Stage E (held-out X_test, y_test) remains STRICTLY LOCKED (`allow_test=False`).
- Preserves `results_v3_1/` completely untouched; writes all outputs to `results_v3_2/`.
- Supports per-shard and per-checkpoint safe resume + live CPU/RAM telemetry via `psutil`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import psutil  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, f1_score  # noqa: E402
from src.adaptive_circuits.adaptive_qnn import NoiseAwareAdaptiveDRQ  # noqa: E402
from src.adaptive_circuits.noise_aware_drq import run_bell_state_noise_probe  # noqa: E402
from src.classical_models.v3_2_pipelines import run_v3_2_classical_suite  # noqa: E402
from src.datasets import load_raw_dataset, prepare_stratified_splits  # noqa: E402
from src.datasets.banknote_v3_2 import prepare_banknote_v3_2_splits  # noqa: E402
from src.hardware_validation.circuit_converter import create_qiskit_drq_circuit  # noqa: E402
from src.hardware_validation.hardware_simulator import (  # noqa: E402
    compute_circuit_state_fidelity,
    evaluate_hardware_calibrated_circuit,
)
from src.hardware_validation.noise_model_builder import build_calibrated_noise_model  # noqa: E402
from src.hardware_validation.transpiler import transpile_for_hardware  # noqa: E402
from src.optimization.controller import NoiseAwareController  # noqa: E402
from src.optimization.resource_optimizer import (  # noqa: E402
    RESOURCE_ACCOUNTING_VERSION,
    ResourceBudget,
)

CANONICAL_SEEDS = [42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512]
NOISE_RATES = [0.000, 0.001, 0.005, 0.010, 0.020, 0.050]
EXTRA_NOISE_CHANNELS = ["amplitude_damping", "phase_damping", "bit_flip"]
EXTRA_NOISE_RATES = [0.005, 0.020, 0.050]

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

OUT_DIR = PROJECT_ROOT / "results_v3_2"
CKPT_DIR = OUT_DIR / "checkpoints"
SHARD_DIR = OUT_DIR / "shards"
LOG_DIR = OUT_DIR / "logs"


def _telemetry_str(t0: float) -> str:
    cpu_pct = psutil.cpu_percent(interval=None)
    vm = psutil.virtual_memory()
    used_gb = vm.used / (1024**3)
    tot_gb = vm.total / (1024**3)
    return f"CPU={cpu_pct:4.1f}% RAM={used_gb:4.2f}/{tot_gb:4.2f}GB ({vm.percent:4.1f}%) elapsed={(time.perf_counter()-t0)/60.0:5.2f}m"


def _log_line(msg: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_p = LOG_DIR / "v3_2_execution.log"
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(log_p, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


# =====================================================================
# STAGE A — Fold-Local Pipeline Classical Suite Across All 4 Datasets
# =====================================================================
def run_classical_seed_job(dataset: str, seed: int) -> str:
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    shard_p = SHARD_DIR / f"classical_{dataset}_s{seed}.json"
    expected_rows = 14 if dataset == "breast_cancer" else 7
    if shard_p.exists():
        data = json.loads(shard_p.read_text(encoding="utf-8"))
        if len(data.get("rows", [])) == expected_rows:
            return f"CACHED classical {dataset} s={seed}"

    t0 = time.perf_counter()
    if dataset == "banknote_authentication":
        pack = prepare_banknote_v3_2_splits(seed=seed, allow_test=False)
        assert pack["test_locked"] is True
        X_tr, y_tr = pack["raw_splits"]["train"]
        X_va, y_va = pack["raw_splits"]["val"]
        nq = 4
        feat_modes = ["Reduced_Features"]
    else:
        X_raw, y_raw, _ = load_raw_dataset(dataset, seed=seed)
        splits = prepare_stratified_splits(X_raw, y_raw, 0.60, 0.20, 0.20, seed=seed)
        X_tr, y_tr = splits["train"]
        X_va, y_va = splits["val"]
        nq = 4 if dataset == "breast_cancer" else 2
        feat_modes = ["Full_Features", "Reduced_Features"] if dataset == "breast_cancer" else ["Reduced_Features"]

    all_rows: list[dict[str, Any]] = []
    for fm in feat_modes:
        rows = run_v3_2_classical_suite(
            X_tr,
            y_tr,
            X_va,
            y_va,
            n_qubits=nq,
            seed=seed,
            n_trials=20,
            n_cv_folds=5,
            feature_mode=fm,
        )
        for r in rows:
            r["dataset"] = dataset
            r["seed"] = int(seed)
            r["split_evaluated"] = "val"
        all_rows.extend(rows)

    _atomic_json_write(
        shard_p,
        {
            "protocol_version": "3.2-scientific-validation",
            "dataset": dataset,
            "seed": seed,
            "wall_time_s": round(time.perf_counter() - t0, 3),
            "rows": all_rows,
        },
    )
    return f"DONE classical {dataset} s={seed} in {time.perf_counter() - t0:.1f}s"


# =====================================================================
# STAGES B & C — Banknote 4-Qubit Quantum Training + Noisy Validation
# =====================================================================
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
    met: dict[str, Any],
    cand_train_t: float,
    lib_train_t: float,
    noisy_eval_t: float,
    sel_t: float,
    bell_t: float,
    n_evaluated: int,
) -> dict[str, Any]:
    return {
        "dataset": ds_name,
        "seed": int(seed),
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


def run_banknote_quantum_seed(seed: int) -> str:
    for _d in (OUT_DIR, CKPT_DIR, SHARD_DIR, LOG_DIR):
        _d.mkdir(parents=True, exist_ok=True)
    shard_p = SHARD_DIR / f"banknote_quantum_s{seed}.json"
    if shard_p.exists():
        return f"CACHED banknote_quantum s={seed}"

    t_job0 = time.perf_counter()
    ds_name = "banknote_authentication"
    n_q = 4
    pack = prepare_banknote_v3_2_splits(seed=seed, allow_test=False)
    assert pack["test_locked"] is True and pack["quantum_angles"]["test"] is None
    X_tr, y_tr = pack["quantum_angles"]["train"]
    X_va, y_va = pack["quantum_angles"]["val"]
    split_hash = pack["hashes"]["train_sha256"]

    ctrl = NoiseAwareController(budget=BUDGET)
    cands = ctrl.generate_candidate_space(n_qubits=n_q)
    assert sorted({c.depth for c in cands}) == [1, 2, 4, 6], f"Unexpected candidate depths: {cands}"

    ckpt_map: dict[str, Path] = {}
    cand_train_times: dict[str, float] = {}
    cand_train_sources: dict[str, str] = {}
    ideal_losses: dict[str, float] = {}

    for cand in cands:
        dst_ckpt = CKPT_DIR / f"{ds_name}_seed{seed}_{cand.arch_id}.npz"
        meta_ckpt = dst_ckpt.with_suffix(".json")
        loaded = False
        if dst_ckpt.exists() and meta_ckpt.exists():
            meta = json.loads(meta_ckpt.read_text(encoding="utf-8"))
            actual_sha = hashlib.sha256(dst_ckpt.read_bytes()).hexdigest()
            if (
                int(meta.get("n_qubits", -1)) == n_q
                and int(meta.get("depth", -1)) == cand.depth
                and meta.get("entanglement") == cand.entanglement
                and float(meta.get("train_time", 0.0)) > 0.0
                and meta.get("npz_sha256", actual_sha) == actual_sha
            ):
                m = NoiseAwareAdaptiveDRQ.load_checkpoint(dst_ckpt, noise_rate=0.0, noise_channel="none")
                tr_t = float(meta["train_time"])
                cand_train_sources[cand.arch_id] = "resumed_ckpt_v3_2"
                loaded = True
                status_tag = "RESUME"

        if not loaded:
            m = NoiseAwareAdaptiveDRQ(
                n_qubits=n_q,
                depth=cand.depth,
                entanglement=cand.entanglement,
                noise_rate=0.0,
                noise_channel="none",
                angle_scaling=1.0,
                budget=BUDGET,
                epochs=25,
                batch_size=16,
                learning_rate=0.06,
                patience=8,
                seed=seed,
            )
            m.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
            m.save_checkpoint(dst_ckpt)
            # Augment checkpoint JSON sidecar with npz_sha256 for safe resume verification
            meta = json.loads(meta_ckpt.read_text(encoding="utf-8"))
            meta["npz_sha256"] = hashlib.sha256(dst_ckpt.read_bytes()).hexdigest()
            meta["resource_accounting_version"] = RESOURCE_ACCOUNTING_VERSION
            _atomic_json_write(meta_ckpt, meta)
            tr_t = float(m.train_time)
            cand_train_sources[cand.arch_id] = "trained_fresh_v3_2"
            status_tag = "FRESH"

        ckpt_map[cand.arch_id] = dst_ckpt
        cand_train_times[cand.arch_id] = tr_t
        ev0 = m.evaluate(X_va, y_va)
        ideal_losses[cand.arch_id] = float(ev0["val_loss"])
        print(
            f"    [banknote s={seed} {status_tag}] {cand.arch_id:11s} F1={ev0['macro_f1']:.3f} loss={ev0['val_loss']:.3f} t={tr_t:.1f}s",
            flush=True,
        )

    lib_train_t = float(sum(cand_train_times.values()))
    cand_by_id = {c.arch_id: c for c in cands}
    feasible_cands = ctrl.filter_feasible_candidates(cands)
    feasible_ids = {c.arch_id for c in feasible_cands}
    assert "L6_circular" not in feasible_ids and len(feasible_cands) == 11

    candidate_rows: list[dict[str, Any]] = []
    policy_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    noise_channel_rows: list[dict[str, Any]] = []

    depol_losses: dict[float, dict[str, float]] = {}
    depol_metrics: dict[float, dict[str, dict[str, Any]]] = {}
    depol_eval_times: dict[float, float] = {}
    bell_probe_cache: dict[tuple[str, float], dict[str, Any]] = {}

    def _get_bell(ch: str, p_val: float) -> dict[str, Any]:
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
                "seed": int(seed),
                "arch_id": cand.arch_id,
                "depth": int(cand.depth),
                "entanglement": cand.entanglement,
                "cnot_gates": int(cand.cnot_gates),
                "circuit_depth": int(cand.circuit_depth),
                "total_gates": int(cand.total_gates),
                "trainable_parameters": int(cand.trainable_parameters),
                "feasible_proto_v3_2": bool(cand.arch_id in feasible_ids),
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

    # Primary Policies ONLY (estimated_noise_adaptive excluded in v3.2!)
    for p in NOISE_RATES:
        ch = "none" if p == 0.0 else "depolarizing"
        for L_fix in (1, 2, 4, 6):
            aid = f"L{L_fix}_linear"
            c_obj = cand_by_id[aid]
            policy_rows.append(_build_policy_row(
                ds_name, seed, ch, p, p, "fixed_baseline", f"FixedDRQ_L{L_fix}",
                aid, c_obj.depth, c_obj.entanglement, depol_metrics[p][aid],
                cand_train_times[aid], cand_train_times[aid], 0.0, 0.0, 0.0, 1,
            ))

        best_none = min(non_ent_cands, key=lambda c: (depol_losses[p][c.arch_id], c.circuit_depth))
        policy_rows.append(_build_policy_row(
            ds_name, seed, ch, p, p, "non_entangling_subset", "NonEntanglingDRQ_Best",
            best_none.arch_id, best_none.depth, best_none.entanglement, depol_metrics[p][best_none.arch_id],
            cand_train_times[best_none.arch_id], sum(cand_train_times[c.arch_id] for c in non_ent_cands),
            depol_eval_times[p] * (len(non_ent_cands) / len(cands)), 0.0, 0.0, len(non_ent_cands),
        ))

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
            policy_rows.append(_build_policy_row(
                ds_name, seed, ch, p, p, sel_mode, pol,
                chosen.arch_id, chosen.depth, chosen.entanglement, depol_metrics[p][chosen.arch_id],
                cand_train_times[chosen.arch_id],
                cand_train_times[chosen.arch_id] if pol == "rule_based" else lib_train_t,
                depol_eval_times[p] if pol not in ("rule_based", "noise_unaware") else 0.0,
                float(dlog["selection_time_s"]), 0.0, int(dlog["n_candidates_evaluated"]),
            ))

        # 7 Penalty & Constraint Ablations
        for ab_name, lg, ld, lr, ab_pol in [
            ("full_objective_adaptive", 0.15, 0.10, 0.20, "objective_adaptive"),
            ("ablation_no_gate_penalty", 0.00, 0.10, 0.20, "objective_adaptive"),
            ("ablation_no_depth_penalty", 0.15, 0.00, 0.20, "objective_adaptive"),
            ("ablation_no_robustness_penalty", 0.15, 0.10, 0.00, "objective_adaptive"),
            ("ablation_no_resource_penalties", 0.00, 0.00, 0.00, "budget_constrained_val"),
            ("ablation_unconstrained_budget", 0.00, 0.00, 0.00, "unconstrained_val_tuned"),
            ("ablation_noise_unaware", 0.15, 0.10, 0.20, "noise_unaware"),
        ]:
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
                "seed": int(seed),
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

    # Extra noise channels + exploratory rule_based vs estimated_rule_based (no estimated_noise_adaptive)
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
            for pol, p_arg, mode_lbl, b_ovh, out_name in [
                ("rule_based", p, "rule_known_p", 0.0, "rule_based"),
                ("rule_based", p_est_ch, "exploratory_bell_probe", bell_ch_t, "estimated_rule_based"),
                ("budget_constrained_val", p, "known_noise_selection", 0.0, "budget_constrained_val"),
                ("objective_adaptive", p, "known_noise_selection", 0.0, "objective_adaptive"),
            ]:
                sel_c, d_lg = ctrl.select_architecture(
                    cands, ch_losses, ideal_losses, p_eff=p_arg, policy=pol, selection_overhead_s=0.0 if pol == "rule_based" else ev_t
                )
                noise_channel_rows.append(_build_policy_row(
                    ds_name, seed, ch, p, p_arg, mode_lbl, out_name,
                    sel_c.arch_id, sel_c.depth, sel_c.entanglement, ch_metrics[sel_c.arch_id],
                    cand_train_times[sel_c.arch_id], cand_train_times[sel_c.arch_id] if pol == "rule_based" else lib_train_t,
                    0.0 if pol == "rule_based" else ev_t, float(d_lg["selection_time_s"]), b_ovh, int(d_lg["n_candidates_evaluated"]),
                ))

    wall_t = time.perf_counter() - t_job0
    _atomic_json_write(
        shard_p,
        {
            "protocol_version": "3.2-scientific-validation",
            "dataset": ds_name,
            "seed": int(seed),
            "split_sha256": split_hash,
            "wall_time_s": round(wall_t, 3),
            "candidate_rows": candidate_rows,
            "policy_rows": policy_rows,
            "ablation_rows": ablation_rows,
            "noise_channel_rows": noise_channel_rows,
        },
    )
    return f"DONE banknote_quantum s={seed} in {wall_t:.1f}s"


# =====================================================================
# STAGE D (Part 1) — Banknote Qiskit Aer Hardware-Inspired Simulation
# =====================================================================
def run_banknote_hw_seed(args: tuple[int, str]) -> str:
    seed, obj_arch = args
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    shard_p = SHARD_DIR / f"banknote_hw_s{seed}.json"
    if shard_p.exists():
        return f"CACHED banknote_hw s={seed}"

    noise_model = build_calibrated_noise_model(
        t1_us=50.0, t2_us=70.0,
        single_gate_ns=35.0, cnot_gate_ns=300.0,
        single_depol_p=0.0005, cnot_depol_p=0.0100,
        readout_error_p=0.0150, n_qubits=4,
    )
    pack = prepare_banknote_v3_2_splits(seed=seed, allow_test=False)
    assert pack["test_locked"] is True
    X_va, y_va = pack["quantum_angles"]["val"]

    rows: list[dict[str, Any]] = []
    for label, arch_id in [("FixedDRQ_L2", "L2_linear"), ("FixedDRQ_L4", "L4_linear"), (f"ObjectiveAdaptive_{obj_arch}", obj_arch)]:
        ckpt = CKPT_DIR / f"banknote_authentication_seed{seed}_{arch_id}.npz"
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
            "dataset": "banknote_authentication",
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

    _atomic_json_write(shard_p, {"dataset": "banknote_authentication", "seed": int(seed), "rows": rows})
    return f"DONE banknote_hw s={seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Protocol v3.2 Validation Execution (Stages A-D, Test Locked)")
    parser.add_argument("--confirm-run", action="store_true", help="Required researcher approval flag")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    if not args.confirm_run:
        print("DRY CHECK ONLY: Pass --confirm-run ONLY after explicit researcher approval.")
        return

    for _d in (OUT_DIR, CKPT_DIR, SHARD_DIR, LOG_DIR):
        _d.mkdir(parents=True, exist_ok=True)

    t_total0 = time.perf_counter()
    psutil.cpu_percent(interval=None)
    peak_ram_gb = 0.0

    def _track_ram() -> float:
        nonlocal peak_ram_gb
        cur = psutil.virtual_memory().used / (1024**3)
        peak_ram_gb = max(peak_ram_gb, cur)
        return cur

    _log_line("=" * 72)
    _log_line(f"PROTOCOL v3.2 VALIDATION SWEEP STARTED (workers={args.workers}, TEST LOCKED)")
    _log_line("=" * 72)

    # STAGE A
    _log_line("[STAGE A] Launching 40 classical Pipeline CV jobs (4 datasets x 10 seeds)...")
    c_jobs = [(ds, s) for ds in ("breast_cancer", "moons", "circles", "banknote_authentication") for s in CANONICAL_SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_classical_seed_job, ds, s): (ds, s) for ds, s in c_jobs}
        for idx, fut in enumerate(as_completed(futs), 1):
            msg = fut.result()
            _track_ram()
            if idx % 5 == 0 or idx == len(c_jobs):
                _log_line(f"  [Stage A {idx:02d}/{len(c_jobs)}] {msg} | {_telemetry_str(t_total0)}")

    all_c_rows: list[dict[str, Any]] = []
    for ds, s in c_jobs:
        all_c_rows.extend(json.loads((SHARD_DIR / f"classical_{ds}_s{s}.json").read_text(encoding="utf-8"))["rows"])
    _save_csv(OUT_DIR / "v3_2_classical_baselines.csv", all_c_rows)
    _log_line(f"[STAGE A COMPLETE] Saved {len(all_c_rows)} classical Pipeline rows.")

    # STAGES B & C
    _log_line("[STAGES B & C] Launching 10 Banknote 4-qubit quantum seeds (120 models + noise/policy/ablation)...")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_banknote_quantum_seed, s): s for s in CANONICAL_SEEDS}
        for idx, fut in enumerate(as_completed(futs), 1):
            msg = fut.result()
            _track_ram()
            _log_line(f"  [Stages B-C {idx:02d}/{len(CANONICAL_SEEDS)}] {msg} | {_telemetry_str(t_total0)}")

    cand_rows, pol_rows, ab_rows, nc_rows = [], [], [], []
    shard_runtimes = []
    for s in CANONICAL_SEEDS:
        d = json.loads((SHARD_DIR / f"banknote_quantum_s{s}.json").read_text(encoding="utf-8"))
        cand_rows.extend(d["candidate_rows"])
        pol_rows.extend(d["policy_rows"])
        ab_rows.extend(d["ablation_rows"])
        nc_rows.extend(d["noise_channel_rows"])
        shard_runtimes.append({"dataset": "banknote_authentication", "seed": s, "wall_time_s": d["wall_time_s"]})

    _save_csv(OUT_DIR / "v3_2_banknote_candidates.csv", cand_rows)
    _save_csv(OUT_DIR / "v3_2_banknote_policies.csv", pol_rows)
    _save_csv(OUT_DIR / "v3_2_banknote_ablations.csv", ab_rows)
    _save_csv(OUT_DIR / "v3_2_banknote_noise_channels.csv", nc_rows)
    _log_line(f"[STAGES B & C COMPLETE] Saved cand={len(cand_rows)}, pol={len(pol_rows)}, ab={len(ab_rows)}, nc={len(nc_rows)}.")

    # STAGE D (Part 1: Aer Hardware-Inspired Simulation)
    _log_line("[STAGE D-HW] Running 10-seed Banknote Qiskit Aer Hardware-Inspired Simulation (270 val samples)...")
    obj_by_seed = {
        r["seed"]: r["selected_arch_id"]
        for r in pol_rows
        if r["policy"] == "objective_adaptive" and abs(float(r["noise_rate"]) - 0.05) < 1e-9
    }
    hw_tasks = [(s, obj_by_seed[s]) for s in CANONICAL_SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_banknote_hw_seed, t): t for t in hw_tasks}
        for idx, fut in enumerate(as_completed(futs), 1):
            msg = fut.result()
            _track_ram()
            _log_line(f"  [Stage D-HW {idx:02d}/{len(hw_tasks)}] {msg} | {_telemetry_str(t_total0)}")

    hw_rows: list[dict[str, Any]] = []
    for s in CANONICAL_SEEDS:
        hw_rows.extend(json.loads((SHARD_DIR / f"banknote_hw_s{s}.json").read_text(encoding="utf-8"))["rows"])
    _save_csv(OUT_DIR / "v3_2_banknote_hardware_inspired.csv", hw_rows)

    total_s = time.perf_counter() - t_total0
    meta_out = {
        "protocol_version": "3.2-scientific-validation",
        "resource_accounting_version": RESOURCE_ACCOUNTING_VERSION,
        "test_split_accessed": False,
        "stages_completed": ["A_classical_pipeline_4datasets", "B_banknote_120_checkpoints", "C_banknote_noisy_val_policies_ablations", "D_banknote_aer_hw_inspired"],
        "total_wall_time_s": round(total_s, 2),
        "total_wall_time_min": round(total_s / 60.0, 2),
        "peak_ram_used_gb": round(peak_ram_gb, 3),
        "row_counts": {
            "v3_2_classical_baselines": len(all_c_rows),
            "v3_2_banknote_candidates": len(cand_rows),
            "v3_2_banknote_policies": len(pol_rows),
            "v3_2_banknote_ablations": len(ab_rows),
            "v3_2_banknote_noise_channels": len(nc_rows),
            "v3_2_banknote_hardware_inspired": len(hw_rows),
        },
        "banknote_shard_runtimes": shard_runtimes,
    }
    _atomic_json_write(LOG_DIR / "v3_2_execution_metadata.json", meta_out)
    _log_line(f"COMPLETED STAGES A-D IN {total_s / 60.0:.2f} min ({total_s:.1f}s) | peak RAM={peak_ram_gb:.2f} GB | test_split_accessed=False")


if __name__ == "__main__":
    main()
