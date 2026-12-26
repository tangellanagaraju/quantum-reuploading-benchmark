"""
scripts/run_stage_e_evaluation.py
=================================
STAGE E — One-Time Held-Out Test Evaluation under Frozen Protocol v3.2.

Strictly obeys all Stage E scientific rules:
1. Verifies `results_stage_e/pretest_verification_report.json` passed before accessing X_test.
2. Evaluates all 480 frozen quantum checkpoints (360 v3.1 + 120 v3.2 Banknote) with ZERO retraining or weight edits.
3. Uses ONLY validation-frozen architecture selection decisions (`pol_map`, `nc_map`, `ab_map`)
   and Stage A frozen classical `best_params` (re-asserting Stage A val F1 bit-level match).
4. Saves EVERY test prediction (`FINAL_TEST_PREDICTIONS.csv`), confusion matrices, metrics,
   inference timings, resources, noise channels, secondary variants (labeled separately),
   and Qiskit Aer hardware-inspired test evaluations (assumed transmon params; NOT physical QPU).
"""

from __future__ import annotations

import ast
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.kernel_approximation import RBFSampler  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_circuits.adaptive_qnn import NoiseAwareAdaptiveDRQ  # noqa: E402
from src.classical_models.v3_2_pipelines import build_preprocessing_steps  # noqa: E402
from src.datasets import (  # noqa: E402
    load_raw_dataset,
    prepare_stratified_splits,
    preprocess_features,
)
from src.datasets.banknote_v3_2 import (  # noqa: E402
    load_deduplicated_banknote,
    prepare_banknote_v3_2_splits,
)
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
)

SEEDS = [42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512]
NOISE_RATES = [0.000, 0.001, 0.005, 0.010, 0.020, 0.050]
EXTRA_NOISE_CHANNELS = ("amplitude_damping", "phase_damping", "bit_flip")
EXTRA_NOISE_RATES = (0.005, 0.020, 0.050)
BASIS_GATES = ["rz", "sx", "x", "cx", "id"]
COUPLING_MAP = [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]]
MAX_WORKERS = 3

DATASET_SPECS = [
    {"name": "banknote_authentication", "n_qubits": 4, "regime": "untouched_fixed_corpus_repeated_holdout", "ckpt_dir": PROJECT_ROOT / "results_v3_2" / "checkpoints"},
    {"name": "moons", "n_qubits": 2, "regime": "confirmatory_independent_synthetic", "ckpt_dir": PROJECT_ROOT / "results_v3_1" / "checkpoints"},
    {"name": "circles", "n_qubits": 2, "regime": "confirmatory_independent_synthetic", "ckpt_dir": PROJECT_ROOT / "results_v3_1" / "checkpoints"},
    {"name": "breast_cancer", "n_qubits": 4, "regime": "exploratory_historical_fixed_corpus", "ckpt_dir": PROJECT_ROOT / "results_v3_1" / "checkpoints"},
]

OUT_DIR = PROJECT_ROOT / "results_stage_e"
SHARD_DIR = OUT_DIR / "shards"
PRED_DIR = OUT_DIR / "pred_chunks"
LOG_DIR = OUT_DIR / "logs"
for _d in (OUT_DIR, SHARD_DIR, PRED_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _log(msg: str) -> None:
    line = f"[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_DIR / "stage_e_execution.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _atomic_json_write(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)


def _compute_full_metrics(y_true: np.ndarray, y_prob1: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    p1 = np.asarray(y_prob1, dtype=float)
    preds = (p1 >= 0.5).astype(int)
    eps = 1e-12
    p1_clip = np.clip(p1, eps, 1.0 - eps)
    loss = float(-np.mean(y_true * np.log(p1_clip) + (1 - y_true) * np.log(1.0 - p1_clip)))
    try:
        auc = float(roc_auc_score(y_true, p1))
    except ValueError:
        auc = 0.5
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, preds, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "roc_auc": auc,
        "classification_loss": loss,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _load_unlocked_splits(ds_name: str, n_q: int, seed: int) -> dict[str, Any]:
    if ds_name == "banknote_authentication":
        X_dedup, _, _ = load_deduplicated_banknote(verify_sha256=True)
        row_to_idx = {np.ascontiguousarray(X_dedup[i]).tobytes(): i for i in range(len(X_dedup))}
        pack = prepare_banknote_v3_2_splits(seed=seed, allow_test=True)
        assert pack["test_locked"] is False and pack["quantum_angles"]["test"] is not None
        X_te_raw, y_te = pack["raw_splits"]["test"]
        idx_test = np.array([row_to_idx[np.ascontiguousarray(r).tobytes()] for r in X_te_raw], dtype=int)
        X_te_ang, y_te_ang = pack["quantum_angles"]["test"]
        assert np.array_equal(y_te, y_te_ang)
        return {
            "raw_train": pack["raw_splits"]["train"],
            "raw_val": pack["raw_splits"]["val"],
            "raw_test": pack["raw_splits"]["test"],
            "ang_test": (X_te_ang, y_te_ang),
            "test_obs_ids": idx_test,
        }

    X_raw, y_raw, _ = load_raw_dataset(ds_name, seed=seed)
    idx_all = np.arange(len(X_raw), dtype=int)
    splits = prepare_stratified_splits(X_raw, y_raw, 0.60, 0.20, 0.20, seed=seed)
    _, idx_temp, _, y_temp = train_test_split(idx_all, y_raw, test_size=0.40, random_state=seed, stratify=y_raw)
    _, idx_test, _, _ = train_test_split(idx_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp)
    assert np.allclose(X_raw[idx_test], splits["test"][0])
    proc = preprocess_features(splits, n_components=n_q, scale_to_quantum_angles=True)
    return {
        "raw_train": splits["train"],
        "raw_val": splits["val"],
        "raw_test": splits["test"],
        "ang_test": (proc["reduced"]["test"], proc["labels"]["test"]),
        "test_obs_ids": idx_test,
    }


def _build_classical_estimator(model_name: str, hp: dict[str, Any], seed: int) -> Any:
    if model_name == "DummyMajority":
        return [("clf", DummyClassifier(strategy="most_frequent"))]
    if model_name == "LogisticRegression":
        return [("clf", LogisticRegression(C=float(hp["C"]), max_iter=1000, random_state=seed))]
    if model_name == "SVM_RBF":
        return [("clf", SVC(C=float(hp["C"]), kernel="rbf", gamma=hp["gamma"], probability=True, random_state=seed))]
    if model_name == "Tuned_RFF":
        return [
            ("rff", RBFSampler(gamma=float(hp["gamma"]), n_components=50, random_state=seed)),
            ("clf", LogisticRegression(C=float(hp["C"]), max_iter=1000, random_state=seed)),
        ]
    if model_name == "RandomForest":
        return [("clf", RandomForestClassifier(n_estimators=int(hp["n_estimators"]), max_depth=int(hp["max_depth"]), random_state=seed))]
    if model_name == "CompactMLP":
        return [("clf", MLPClassifier(hidden_layer_sizes=(6,), max_iter=300, random_state=seed, early_stopping=False))]
    if model_name == "StandardMLP":
        return [("clf", MLPClassifier(hidden_layer_sizes=(32,), max_iter=300, random_state=seed, early_stopping=False))]
    raise ValueError(f"Unknown model_name={model_name}")


def run_classical_test_stage() -> tuple[list[dict[str, Any]], float]:
    shard_p = SHARD_DIR / "classical_test.json"
    pred_p = PRED_DIR / "classical_test_preds.csv"
    if shard_p.exists() and pred_p.exists():
        d = json.loads(shard_p.read_text(encoding="utf-8"))
        return d["rows"], float(d["max_val_match_delta"])

    df_a = pd.read_csv(PROJECT_ROOT / "results_v3_2" / "v3_2_classical_baselines.csv")
    ds_map = {d["name"]: d for d in DATASET_SPECS}
    rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    max_val_delta = 0.0

    # Cache splits per (dataset, seed)
    split_cache: dict[tuple[str, int], dict[str, Any]] = {}
    for _, r in df_a.iterrows():
        ds_name = str(r["dataset"])
        seed = int(r["seed"])
        model_name = str(r["model"])
        feat_mode = str(r["feature_space"])
        n_q = int(ds_map[ds_name]["n_qubits"])
        regime = str(ds_map[ds_name]["regime"])
        hp = ast.literal_eval(str(r["best_params"]))

        key = (ds_name, seed)
        if key not in split_cache:
            split_cache[key] = _load_unlocked_splits(ds_name, n_q, seed)
        sp = split_cache[key]
        X_tr, y_tr = sp["raw_train"]
        X_va, y_va = sp["raw_val"]
        X_te, y_te = sp["raw_test"]
        obs_ids = sp["test_obs_ids"]

        reduce_dims = n_q if feat_mode == "Reduced_Features" else None
        prep_steps = build_preprocessing_steps(reduce_dims, int(X_tr.shape[1]), scale_to_quantum_angles=True)
        pipe = Pipeline(prep_steps + _build_classical_estimator(model_name, hp, seed))
        pipe.fit(X_tr, y_tr)

        # Verify exact Stage A validation reproduction before scoring X_test
        va_pred = pipe.predict(X_va)
        va_f1 = float(f1_score(y_va, va_pred, average="macro", zero_division=0))
        max_val_delta = max(max_val_delta, abs(va_f1 - float(r["eval_macro_f1"])))
        assert max_val_delta < 1e-10, f"Stage A reproduction mismatch on {ds_name} s={seed} {model_name}: {max_val_delta}"

        t0 = time.perf_counter()
        if hasattr(pipe, "predict_proba"):
            p1_te = pipe.predict_proba(X_te)[:, 1]
        else:
            dec = pipe.decision_function(X_te)
            p1_te = 1.0 / (1.0 + np.exp(-np.clip(dec, -20.0, 20.0)))
        preds_te = (p1_te >= 0.5).astype(int)
        inf_t = time.perf_counter() - t0

        met = _compute_full_metrics(y_te, p1_te)
        rows.append({
            "dataset": ds_name,
            "statistical_regime": regime,
            "seed": seed,
            "feature_space": feat_mode,
            "model": model_name,
            "trainable_parameters": int(r["trainable_parameters"]),
            "tuning_budget": str(r["tuning_budget"]),
            "best_params": str(r["best_params"]),
            "stage_a_val_macro_f1": float(r["eval_macro_f1"]),
            "test_infer_time_s": float(inf_t),
            **{f"test_{k}": v for k, v in met.items()},
        })
        p_clip = np.clip(p1_te, 1e-12, 1.0 - 1e-12)
        logits = np.log(p_clip / (1.0 - p_clip))
        for i in range(len(X_te)):
            pred_rows.append({
                "split": "held_out_test",
                "model_family": "classical_pipeline",
                "dataset": ds_name,
                "statistical_regime": regime,
                "observation_id": int(obs_ids[i]),
                "seed": seed,
                "model_or_policy": f"{model_name}__{feat_mode}",
                "arch_id": "classical",
                "noise_channel": "none",
                "noise_rate": 0.0,
                "true_label": int(y_te[i]),
                "predicted_label": int(preds_te[i]),
                "predicted_probability": float(p1_te[i]),
                "classification_score": float(logits[i]),
                "checkpoint_sha256": "stage_a_frozen_pipeline",
            })

    pd.DataFrame(pred_rows).to_csv(pred_p, index=False)
    _atomic_json_write(shard_p, {"rows": rows, "max_val_match_delta": float(max_val_delta)})
    return rows, max_val_delta


def _run_quantum_test_shard(args: tuple[str, int, str, str]) -> str:
    ds_name, n_q, regime, seed = args[0], int(args[1]), args[2], int(args[3])
    shard_p = SHARD_DIR / f"qtest_{ds_name}_s{seed}.json"
    pred_p = PRED_DIR / f"qtest_{ds_name}_s{seed}.csv"
    if shard_p.exists() and pred_p.exists():
        return f"CACHED qtest {ds_name} s={seed}"

    t0 = time.perf_counter()
    ckpt_dir = PROJECT_ROOT / ("results_v3_2" if ds_name == "banknote_authentication" else "results_v3_1") / "checkpoints"
    pretest = json.loads((OUT_DIR / "pretest_verification_report.json").read_text(encoding="utf-8"))
    pol_map = pretest["validation_decisions_frozen"]["pol_map"]
    nc_map = pretest["validation_decisions_frozen"]["nc_map"]
    ab_map = pretest["validation_decisions_frozen"]["ab_map"]

    sp = _load_unlocked_splits(ds_name, n_q, seed)
    X_te, y_te = sp["ang_test"]
    obs_ids = sp["test_obs_ids"]

    ctrl = NoiseAwareController(budget=ResourceBudget())
    cands = ctrl.generate_candidate_space(n_qubits=n_q)

    cond_list: list[tuple[str, float]] = [
        ("none" if p == 0.0 else "depolarizing", float(p)) for p in NOISE_RATES
    ] + [
        (ch, float(p)) for ch in EXTRA_NOISE_CHANNELS for p in EXTRA_NOISE_RATES
    ]

    cand_rows: list[dict[str, Any]] = []
    pol_rows: list[dict[str, Any]] = []
    nc_rows: list[dict[str, Any]] = []
    ab_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    cond_metrics: dict[tuple[str, float], dict[str, dict[str, Any]]] = {}
    ckpt_shas: dict[str, str] = {}
    for cand in cands:
        ckpt = ckpt_dir / f"{ds_name}_seed{seed}_{cand.arch_id}.npz"
        ckpt_shas[cand.arch_id] = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:16]

    for ch, p in cond_list:
        cond_metrics[(ch, p)] = {}
        for cand in cands:
            ckpt = ckpt_dir / f"{ds_name}_seed{seed}_{cand.arch_id}.npz"
            m = NoiseAwareAdaptiveDRQ.load_checkpoint(ckpt, noise_rate=p, noise_channel=ch)
            t_ev = time.perf_counter()
            probs = np.asarray(m.predict_proba(X_te), dtype=float)
            inf_t = time.perf_counter() - t_ev
            p1 = probs[:, 1]
            preds = (p1 >= 0.5).astype(int)
            p_clip = np.clip(p1, 1e-12, 1.0 - 1e-12)
            logits = np.log(p_clip / (1.0 - p_clip))

            met = _compute_full_metrics(y_te, p1)
            rec = {
                "dataset": ds_name,
                "statistical_regime": regime,
                "seed": seed,
                "arch_id": cand.arch_id,
                "depth_layers": int(cand.depth),
                "entanglement": cand.entanglement,
                "circuit_depth": int(cand.circuit_depth),
                "cnot_gates": int(cand.cnot_gates),
                "total_gates": int(cand.total_gates),
                "trainable_parameters": int(cand.trainable_parameters),
                "noise_channel": ch,
                "noise_rate": float(p),
                "test_infer_time_s": float(inf_t),
                "checkpoint_sha256": ckpt_shas[cand.arch_id],
                **{f"test_{k}": v for k, v in met.items()},
            }
            cand_rows.append(rec)
            cond_metrics[(ch, p)][cand.arch_id] = rec

            for i in range(len(X_te)):
                pred_rows.append({
                    "split": "held_out_test",
                    "model_family": "quantum_drq",
                    "dataset": ds_name,
                    "statistical_regime": regime,
                    "observation_id": int(obs_ids[i]),
                    "seed": seed,
                    "model_or_policy": "candidate",
                    "arch_id": cand.arch_id,
                    "noise_channel": ch,
                    "noise_rate": float(p),
                    "true_label": int(y_te[i]),
                    "predicted_label": int(preds[i]),
                    "predicted_probability": float(p1[i]),
                    "classification_score": float(logits[i]),
                    "checkpoint_sha256": ckpt_shas[cand.arch_id],
                })

    # Map frozen validation-selected architectures cleanly onto test metrics
    primary_pols = {
        "FixedDRQ_L1", "FixedDRQ_L2", "FixedDRQ_L4", "FixedDRQ_L6",
        "NonEntanglingDRQ_Best", "global_best_fixed", "noise_unaware",
        "rule_based", "objective_adaptive",
    }
    secondary_pols = {"budget_constrained_val", "unconstrained_val_tuned"}

    for p in NOISE_RATES:
        ch = "none" if p == 0.0 else "depolarizing"
        for pol in sorted(primary_pols | secondary_pols):
            sel_aid = pol_map[f"{ds_name}|{seed}|{ch}|{p:.3f}|{pol}"]
            base = dict(cond_metrics[(ch, p)][sel_aid])
            base["policy"] = pol
            base["comparison_tier"] = "primary" if pol in primary_pols else "secondary_unconstrained"
            base["selection_source"] = "frozen_validation_only"
            base["resource_accounting_version"] = RESOURCE_ACCOUNTING_VERSION
            pol_rows.append(base)

        for ab_var in sorted({
            "ablation_no_depth_penalty", "ablation_no_gate_penalty",
            "ablation_no_resource_penalties", "ablation_no_robustness_penalty",
            "ablation_noise_unaware", "ablation_unconstrained_budget", "full_objective_adaptive",
        }):
            sel_aid = ab_map[f"{ds_name}|{seed}|{p:.3f}|{ab_var}"]
            base = dict(cond_metrics[(ch, p)][sel_aid])
            base["ablation_variant"] = ab_var
            base["comparison_tier"] = "primary" if ab_var == "full_objective_adaptive" else "secondary_ablation"
            base["selection_source"] = "frozen_validation_only"
            ab_rows.append(base)

    for ch in EXTRA_NOISE_CHANNELS:
        for p in EXTRA_NOISE_RATES:
            for pol in ("FixedDRQ_L4", "NonEntanglingDRQ_Best", "budget_constrained_val", "estimated_rule_based", "objective_adaptive", "rule_based"):
                sel_aid = nc_map[f"{ds_name}|{seed}|{ch}|{p:.3f}|{pol}"]
                base = dict(cond_metrics[(ch, p)][sel_aid])
                base["policy"] = pol
                base["comparison_tier"] = (
                    "exploratory_bell_probe" if pol == "estimated_rule_based"
                    else ("secondary_unconstrained" if pol == "budget_constrained_val" else "primary")
                )
                base["selection_source"] = "frozen_validation_only"
                nc_rows.append(base)

    pd.DataFrame(pred_rows).to_csv(pred_p, index=False)
    wall_t = time.perf_counter() - t0
    _atomic_json_write(shard_p, {
        "dataset": ds_name,
        "seed": seed,
        "wall_time_s": round(wall_t, 3),
        "cand_rows": cand_rows,
        "pol_rows": pol_rows,
        "nc_rows": nc_rows,
        "ab_rows": ab_rows,
    })
    return f"DONE qtest {ds_name} s={seed} in {wall_t:.1f}s | preds={len(pred_rows)}"


def _run_hw_test_worker(args: tuple[str, int, str]) -> str:
    ds_name, seed, regime = args[0], int(args[1]), args[2]
    shard_p = SHARD_DIR / f"hw_test_{ds_name}_s{seed}.json"
    if shard_p.exists():
        return f"CACHED hw_test {ds_name} s={seed}"

    pretest = json.loads((OUT_DIR / "pretest_verification_report.json").read_text(encoding="utf-8"))
    obj_arch = pretest["validation_decisions_frozen"]["pol_map"][f"{ds_name}|{seed}|depolarizing|0.050|objective_adaptive"]
    ckpt_dir = PROJECT_ROOT / ("results_v3_2" if ds_name == "banknote_authentication" else "results_v3_1") / "checkpoints"

    sp = _load_unlocked_splits(ds_name, 4, seed)
    X_te, y_te = sp["ang_test"]

    noise_model = build_calibrated_noise_model(
        t1_us=50.0, t2_us=70.0,
        single_gate_ns=35.0, cnot_gate_ns=300.0,
        single_depol_p=0.0005, cnot_depol_p=0.0100,
        readout_error_p=0.0150, n_qubits=4,
    )
    rows: list[dict[str, Any]] = []
    for label, aid in [("FixedDRQ_L4", "L4_linear"), ("FixedDRQ_L2", "L2_linear"), (f"ObjectiveAdaptive_{obj_arch}", obj_arch)]:
        ckpt = ckpt_dir / f"{ds_name}_seed{seed}_{aid}.npz"
        m = NoiseAwareAdaptiveDRQ.load_checkpoint(ckpt)
        w_np = np.asarray(m.weights, dtype=float)
        mw_np = np.asarray(m.meas_weights, dtype=float)
        b_val = float(m.bias)

        id_preds, hw_preds, fids = [], [], []
        t0 = time.perf_counter()
        last_tr = None
        for idx, x in enumerate(X_te):
            qc_log = create_qiskit_drq_circuit(x, w_np, n_qubits=4, depth=m.depth, entanglement=m.entanglement, alpha=m.alpha)
            qc_tr = transpile_for_hardware(qc_log, basis_gates=BASIS_GATES, coupling_map=COUPLING_MAP, optimization_level=2, seed=seed)
            last_tr = qc_tr
            r_id = evaluate_hardware_calibrated_circuit(qc_tr, None, 1024, seed + idx, mw_np, b_val, m.logit_scale, True)
            r_hw = evaluate_hardware_calibrated_circuit(qc_tr, noise_model, 1024, seed + idx, mw_np, b_val, m.logit_scale, True)
            id_preds.append(r_id["predicted_class"])
            hw_preds.append(r_hw["predicted_class"])
            if idx < 20:
                fids.append(compute_circuit_state_fidelity(qc_tr, noise_model=noise_model))
        elapsed = time.perf_counter() - t0
        ops = dict(last_tr.count_ops())
        id_f1 = float(f1_score(y_te, id_preds, average="macro", zero_division=0))
        hw_f1 = float(f1_score(y_te, hw_preds, average="macro", zero_division=0))
        rows.append({
            "dataset": ds_name,
            "statistical_regime": regime,
            "seed": seed,
            "model_label": label,
            "arch_id": aid,
            "n_test_samples": int(len(X_te)),
            "shots": 1024,
            "ideal_aer_macro_f1": id_f1,
            "ideal_aer_bal_acc": float(balanced_accuracy_score(y_te, id_preds)),
            "hw_inspired_macro_f1": hw_f1,
            "hw_inspired_bal_acc": float(balanced_accuracy_score(y_te, hw_preds)),
            "f1_retention_ratio": float(hw_f1 / id_f1) if id_f1 > 0 else 0.0,
            "mean_state_fidelity": float(np.mean(fids)),
            "transpiled_depth": int(last_tr.depth()),
            "transpiled_cx_count": int(ops.get("cx", 0)),
            "simulation_label": "Hardware-inspired Aer density_matrix on X_test (assumed transmon params; NOT physical QPU)",
            "eval_time_s": float(elapsed),
        })
    _atomic_json_write(shard_p, {"rows": rows})
    return f"DONE hw_test {ds_name} s={seed}"


def main() -> None:
    if "--confirm-run" not in sys.argv:
        print("DRY CHECK: Pass --confirm-run ONLY after pretest_verification_report.json passed.")
        return

    pre_p = OUT_DIR / "pretest_verification_report.json"
    assert pre_p.exists(), "Run scripts/run_stage_e_pretest_verification.py first!"
    pre = json.loads(pre_p.read_text(encoding="utf-8"))
    assert pre["checks"]["pretest_gate_status"] == "ALL_INTEGRITY_CHECKS_PASSED_READY_FOR_AUTHORIZED_STAGE_E"

    t_all0 = time.perf_counter()
    peak_ram = psutil.virtual_memory().used / (1024 ** 3)
    _log("=" * 72)
    _log(f"STAGE E HELD-OUT TEST EVALUATION STARTED (workers={MAX_WORKERS}, 480 frozen ckpts)")
    _log("=" * 72)

    # 1. Classical held-out test pass
    _log("[E1/4] Evaluating all 350 Stage A classical Pipeline models on X_test...")
    c_rows, max_val_delta = run_classical_test_stage()
    pd.DataFrame(c_rows).to_csv(PROJECT_ROOT / "FINAL_CLASSICAL_BASELINE_RESULTS.csv", index=False)
    _log(f"[E1 COMPLETE] Saved {len(c_rows)} rows to FINAL_CLASSICAL_BASELINE_RESULTS.csv | Stage A val match max_delta={max_val_delta:.3e}")

    # 2. Quantum held-out test pass across 40 (dataset, seed) shards
    _log("[E2/4] Evaluating all 480 frozen quantum checkpoints across 6 depol + 9 extra channels...")
    q_tasks = [(d["name"], d["n_qubits"], d["regime"], s) for d in DATASET_SPECS for s in SEEDS]
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = {pool.submit(_run_quantum_test_shard, t): t for t in q_tasks}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            msg = fut.result()
            mem = psutil.virtual_memory()
            peak_ram = max(peak_ram, mem.used / (1024 ** 3))
            _log(f"  [E2 {done:02d}/40] {msg} | CPU={psutil.cpu_percent(interval=None):.1f}% RAM={mem.used/(1024**3):.2f}/{mem.total/(1024**3):.2f}GB")

    all_cand, all_pol, all_nc, all_ab = [], [], [], []
    for ds, _, _, s in q_tasks:
        sh = json.loads((SHARD_DIR / f"qtest_{ds}_s{s}.json").read_text(encoding="utf-8"))
        all_cand.extend(sh["cand_rows"])
        all_pol.extend(sh["pol_rows"])
        all_nc.extend(sh["nc_rows"])
        all_ab.extend(sh["ab_rows"])

    df_cand = pd.DataFrame(all_cand)
    df_pol = pd.DataFrame(all_pol)
    df_nc = pd.DataFrame(all_nc)
    df_ab = pd.DataFrame(all_ab)

    df_cand.to_csv(OUT_DIR / "stage_e_candidate_test_results.csv", index=False)
    df_pol.to_csv(OUT_DIR / "stage_e_policy_test_results.csv", index=False)
    df_nc.to_csv(OUT_DIR / "stage_e_noise_channels_test_results.csv", index=False)
    df_ab.to_csv(OUT_DIR / "stage_e_ablation_test_results.csv", index=False)

    # Export clean root deliverables
    df_pol[df_pol["comparison_tier"] == "primary"].to_csv(PROJECT_ROOT / "FINAL_HELD_OUT_TEST_RESULTS.csv", index=False)
    df_pol[df_pol["policy"].isin(["FixedDRQ_L1", "FixedDRQ_L2", "FixedDRQ_L4", "FixedDRQ_L6", "NonEntanglingDRQ_Best", "global_best_fixed", "noise_unaware", "rule_based"])].to_csv(
        PROJECT_ROOT / "FINAL_QUANTUM_BASELINE_RESULTS.csv", index=False
    )
    df_pol[df_pol["policy"].isin(["objective_adaptive", "budget_constrained_val", "unconstrained_val_tuned"])].to_csv(
        PROJECT_ROOT / "FINAL_ADAPTIVE_MODEL_RESULTS.csv", index=False
    )

    # Resource summary export
    res_df = df_pol.groupby(["dataset", "statistical_regime", "noise_rate", "policy", "comparison_tier"]).agg(
        circuit_depth_mean=("circuit_depth", "mean"),
        cnot_gates_mean=("cnot_gates", "mean"),
        total_gates_mean=("total_gates", "mean"),
        trainable_parameters_mean=("trainable_parameters", "mean"),
        test_macro_f1_mean=("test_macro_f1", "mean"),
        test_infer_time_mean_s=("test_infer_time_s", "mean"),
    ).reset_index()
    res_df.to_csv(PROJECT_ROOT / "FINAL_RESOURCE_ANALYSIS.csv", index=False)
    _log(f"[E2 COMPLETE] cand={len(df_cand)}, pol={len(df_pol)}, nc={len(df_nc)}, ab={len(df_ab)}")

    # 3. Hardware-inspired Qiskit Aer evaluation on 4-qubit benchmarks
    _log("[E3/4] Running 20-shard Qiskit Aer Hardware-Inspired Test Evaluation (Banknote + Breast Cancer)...")
    hw_tasks = [(ds, s, reg) for ds, reg in [("banknote_authentication", "untouched_fixed_corpus_repeated_holdout"), ("breast_cancer", "exploratory_historical_fixed_corpus")] for s in SEEDS]
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = {pool.submit(_run_hw_test_worker, t): t for t in hw_tasks}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            msg = fut.result()
            mem = psutil.virtual_memory()
            peak_ram = max(peak_ram, mem.used / (1024 ** 3))
            _log(f"  [E3 {done:02d}/20] {msg} | CPU={psutil.cpu_percent(interval=None):.1f}% RAM={mem.used/(1024**3):.2f}/{mem.total/(1024**3):.2f}GB")

    hw_rows = []
    for ds, s, _ in hw_tasks:
        hw_rows.extend(json.loads((SHARD_DIR / f"hw_test_{ds}_s{s}.json").read_text(encoding="utf-8"))["rows"])
    pd.DataFrame(hw_rows).to_csv(OUT_DIR / "stage_e_hardware_inspired_test.csv", index=False)
    _log(f"[E3 COMPLETE] Saved {len(hw_rows)} hardware-inspired test rows.")

    # 4. Stream-merge all individual predictions into FINAL_TEST_PREDICTIONS.csv
    _log("[E4/4] Merging all individual test predictions cleanly into FINAL_TEST_PREDICTIONS.csv...")
    chunk_files = [PRED_DIR / "classical_test_preds.csv"] + [PRED_DIR / f"qtest_{ds}_s{s}.csv" for ds, _, _, s in q_tasks]
    total_pred_rows = 0
    out_pred_path = PROJECT_ROOT / "FINAL_TEST_PREDICTIONS.csv"
    with open(out_pred_path, "w", encoding="utf-8", newline="") as out_f:
        for i, cp in enumerate(chunk_files):
            with open(cp, encoding="utf-8") as in_f:
                header = in_f.readline()
                if i == 0:
                    out_f.write(header)
                for line in in_f:
                    out_f.write(line)
                    total_pred_rows += 1

    wall_total = time.perf_counter() - t_all0
    meta = {
        "stage": "E_final_held_out_test",
        "protocol_version": "3.2-stage-e",
        "resource_accounting_version": RESOURCE_ACCOUNTING_VERSION,
        "test_split_accessed": True,
        "authorizer": "PI_explicit_approval_Option_1",
        "total_wall_time_s": round(wall_total, 2),
        "peak_ram_used_gb": round(peak_ram, 3),
        "stage_a_val_reproduction_max_delta": float(max_val_delta),
        "total_prediction_records": total_pred_rows,
        "row_counts": {
            "FINAL_CLASSICAL_BASELINE_RESULTS": len(c_rows),
            "stage_e_candidate_test_results": len(df_cand),
            "stage_e_policy_test_results": len(df_pol),
            "FINAL_HELD_OUT_TEST_RESULTS": int((df_pol["comparison_tier"] == "primary").sum()),
            "stage_e_noise_channels_test_results": len(df_nc),
            "stage_e_ablation_test_results": len(df_ab),
            "stage_e_hardware_inspired_test": len(hw_rows),
        },
    }
    _atomic_json_write(LOG_DIR / "stage_e_execution_metadata.json", meta)
    _log(f"COMPLETED STAGE E IN {wall_total/60:.2f} min | predictions={total_pred_rows} | peak RAM={peak_ram:.2f} GB")


if __name__ == "__main__":
    main()
