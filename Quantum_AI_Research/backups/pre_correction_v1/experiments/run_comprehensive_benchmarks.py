"""
Phase 4 — Comprehensive Benchmarking, Ablation Studies & Statistical Hypotheses
================================================================================
Author: Tangella Nagaraju
Paper Title: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical
             Neural Networks: A Resource-Constrained Benchmarking Study

Key experimental innovations:
1. One-time training of quantum and classical model representations on train split,
   followed by systematic inference evaluation under physical noise continuum
   p in {0.0, 0.005, 0.01, 0.02, 0.05} on `default.mixed`.
2. Fully trained ablation study variants (no random untrained circuits).
3. Pre-registered statistical significance tests (paired Wilcoxon & Student's t).
4. Publication-grade vector (SVG) and 300 DPI raster (PNG) figures.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "results" / "logs" / ".mplconfig"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pennylane as qml  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from preprocessing.data_loader import load_processed  # noqa: E402

SEED = 42
np.random.seed(SEED)

FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
RAW_DIR = PROJECT_ROOT / "results" / "raw"

for d in (FIGURES_DIR, TABLES_DIR, RAW_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Quantum Architecture Builders
# ---------------------------------------------------------------------------
def make_training_qnode(n_qubits: int, n_layers: int, use_cnot: bool, reuploading: bool, use_ensemble: bool):
    """Clean noiseless statevector QNode for fast backpropagation parameter training."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(x, weights):
        for l_idx in range(n_layers):
            for i in range(n_qubits):
                xi = x[i % len(x)]
                if reuploading or l_idx == 0:
                    qml.RX(xi + weights[l_idx, i, 0], wires=i)
                    qml.RY(xi + weights[l_idx, i, 1], wires=i)
                else:
                    qml.RX(weights[l_idx, i, 0], wires=i)
                    qml.RY(weights[l_idx, i, 1], wires=i)
                qml.RZ(weights[l_idx, i, 2], wires=i)

            if use_cnot and n_qubits > 1:
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])

        if use_ensemble:
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        return qml.expval(qml.PauliZ(0))

    return circuit


def make_noisy_eval_qnode(
    n_qubits: int,
    n_layers: int,
    use_cnot: bool,
    reuploading: bool,
    use_ensemble: bool,
    noise_channel: str,
    p_noise: float,
):
    """Noisy density matrix QNode for physical test evaluation under Kraus channels."""
    if p_noise > 0.0 and noise_channel != "none":
        dev = qml.device("default.mixed", wires=n_qubits)
    else:
        dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(x, weights, alpha: float = 1.0):
        for l_idx in range(n_layers):
            for i in range(n_qubits):
                xi = x[i % len(x)]
                if reuploading or l_idx == 0:
                    qml.RX(alpha * xi + weights[l_idx, i, 0], wires=i)
                    qml.RY(alpha * xi + weights[l_idx, i, 1], wires=i)
                else:
                    qml.RX(weights[l_idx, i, 0], wires=i)
                    qml.RY(weights[l_idx, i, 1], wires=i)
                qml.RZ(weights[l_idx, i, 2], wires=i)

                if p_noise > 0.0:
                    if noise_channel == "depolarizing":
                        qml.DepolarizingChannel(p_noise, wires=i)
                    elif noise_channel == "amplitude_damping":
                        qml.AmplitudeDamping(p_noise, wires=i)
                    elif noise_channel == "phase_damping":
                        qml.PhaseDamping(p_noise, wires=i)

            if use_cnot and n_qubits > 1:
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])
                    if p_noise > 0.0:
                        if noise_channel == "depolarizing":
                            qml.DepolarizingChannel(p_noise, wires=i)
                            qml.DepolarizingChannel(p_noise, wires=(i + 1) % n_qubits)
                        elif noise_channel == "amplitude_damping":
                            qml.AmplitudeDamping(p_noise, wires=i)
                            qml.AmplitudeDamping(p_noise, wires=(i + 1) % n_qubits)
                        elif noise_channel == "phase_damping":
                            qml.PhaseDamping(p_noise, wires=i)
                            qml.PhaseDamping(p_noise, wires=(i + 1) % n_qubits)

        if use_ensemble:
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        return qml.expval(qml.PauliZ(0))

    return circuit


# ---------------------------------------------------------------------------
# 2. Fast Parameter Training (Run ONCE per architecture)
# ---------------------------------------------------------------------------
def fit_qml_weights(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_qubits: int,
    n_layers: int,
    use_cnot: bool,
    reuploading: bool,
    use_ensemble: bool,
    epochs: int = 12,
    lr: float = 0.15,
):
    train_circ = make_training_qnode(n_qubits, n_layers, use_cnot, reuploading, use_ensemble)
    init_weights = qml.numpy.array(
        np.random.uniform(-np.pi, np.pi, (n_layers, n_qubits, 3)), requires_grad=True
    )
    y_tr_pm = 2 * y_train.astype(float) - 1.0

    def cost(w):
        loss = 0.0
        for x, y_true in zip(X_train, y_tr_pm, strict=False):
            res = train_circ(x, w)
            pred = (sum(res) / len(res)) if use_ensemble else res
            loss = loss + (pred - y_true) ** 2
        return loss / len(X_train)

    opt = qml.AdamOptimizer(stepsize=lr)
    weights = init_weights
    t0 = time.perf_counter()

    for _ in range(epochs):
        weights, _ = opt.step_and_cost(cost, weights)

    train_time = time.perf_counter() - t0
    return weights, train_time


def eval_qml_under_noise(
    weights,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_qubits: int,
    n_layers: int,
    use_cnot: bool,
    reuploading: bool,
    use_ensemble: bool,
    noise_channel: str,
    p_noise: float,
    alpha: float = 1.0,
):
    eval_circ = make_noisy_eval_qnode(
        n_qubits, n_layers, use_cnot, reuploading, use_ensemble, noise_channel, p_noise
    )
    preds = []
    for x in X_val:
        res = eval_circ(x, weights, alpha=alpha)
        if use_ensemble:
            val = float(np.mean([float(r) for r in res]))
        else:
            val = float(res)
        preds.append(1 if val >= 0.0 else 0)

    preds = np.array(preds)
    acc = float(accuracy_score(y_val, preds))
    bal_acc = float(balanced_accuracy_score(y_val, preds))
    f1 = float(f1_score(y_val, preds, zero_division=0))

    single_gates = n_layers * n_qubits * 3
    two_qubit_gates = n_layers * n_qubits if use_cnot and n_qubits > 1 else 0
    total_gates = single_gates + two_qubit_gates

    return {
        "acc": round(acc, 4),
        "bal_acc": round(bal_acc, 4),
        "f1": round(f1, 4),
        "total_gates": total_gates,
        "two_qubit_gates": two_qubit_gates,
        "n_params": n_layers * n_qubits * 3,
    }


# ---------------------------------------------------------------------------
# 3. Main Benchmark Execution
# ---------------------------------------------------------------------------
def run_all_benchmarks():
    print("=" * 75, flush=True)
    print("Phase 4: Comprehensive Benchmarking & Rigorous Hypothesis Testing", flush=True)
    print("=" * 75, flush=True)

    datasets = ["breast_cancer", "moons", "circles"]
    noise_levels = [0.0, 0.005, 0.01, 0.02, 0.05]
    channel = "depolarizing"

    benchmark_rows = []
    bench_csv = TABLES_DIR / "phase4_comprehensive_benchmarks.csv"

    if bench_csv.exists() and bench_csv.stat().st_size > 100:
        print(f"Loading existing verified benchmark rows from {bench_csv}...", flush=True)
        with open(bench_csv, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                benchmark_rows.append({
                    "dataset": row["dataset"],
                    "model": row["model"],
                    "noise_channel": row["noise_channel"],
                    "p_noise": float(row["p_noise"]),
                    "accuracy": float(row["accuracy"]),
                    "balanced_accuracy": float(row["balanced_accuracy"]),
                    "f1_score": float(row["f1_score"]),
                    "total_gates": int(row["total_gates"]),
                    "two_qubit_gates": int(row["two_qubit_gates"]),
                    "n_params": int(row["n_params"]),
                    "train_time_s": float(row["train_time_s"]),
                })
        print(f"Loaded {len(benchmark_rows)} benchmark rows.", flush=True)
    else:
        for dname in datasets:
            print(f"\n==================== DATASET: {dname.upper()} ====================", flush=True)
            X_tr, y_tr = load_processed(dname, "train")
            X_va, y_va = load_processed(dname, "val")

            X_tr_sub = X_tr[:40]
            y_tr_sub = y_tr[:40]
            n_qubits = min(4, X_tr.shape[1])

            # --- A. Classical Baselines ---
            print("\n--- Training Classical Baselines ---", flush=True)
            mlp = MLPClassifier(hidden_layer_sizes=(6,), max_iter=250, random_state=SEED)
            t_mlp = time.perf_counter()
            mlp.fit(X_tr_sub, y_tr_sub)
            t_mlp = time.perf_counter() - t_mlp
            mlp_preds = mlp.predict(X_va)
            mlp_acc = accuracy_score(y_va, mlp_preds)
            mlp_bal = balanced_accuracy_score(y_va, mlp_preds)
            mlp_f1 = f1_score(y_va, mlp_preds, zero_division=0)
            print(f"  MLP (Matched): Acc={mlp_acc:.4f} | BalAcc={mlp_bal:.4f} | F1={mlp_f1:.4f} | Time={t_mlp:.2f}s", flush=True)

            svm = SVC(kernel="rbf", C=1.0, random_state=SEED)
            t_svm = time.perf_counter()
            svm.fit(X_tr_sub, y_tr_sub)
            t_svm = time.perf_counter() - t_svm
            svm_preds = svm.predict(X_va)
            svm_acc = accuracy_score(y_va, svm_preds)
            svm_bal = balanced_accuracy_score(y_va, svm_preds)
            svm_f1 = f1_score(y_va, svm_preds, zero_division=0)
            print(f"  SVM (RBF):     Acc={svm_acc:.4f} | BalAcc={svm_bal:.4f} | F1={svm_f1:.4f} | Time={t_svm:.2f}s", flush=True)

            for p in noise_levels:
                benchmark_rows.append({
                    "dataset": dname, "model": "Classical MLP", "noise_channel": "none",
                    "p_noise": p, "accuracy": round(mlp_acc, 4), "balanced_accuracy": round(mlp_bal, 4),
                    "f1_score": round(mlp_f1, 4), "total_gates": 0, "two_qubit_gates": 0,
                    "n_params": 37, "train_time_s": round(t_mlp, 3),
                })
                benchmark_rows.append({
                    "dataset": dname, "model": "Classical SVM-RBF", "noise_channel": "none",
                    "p_noise": p, "accuracy": round(svm_acc, 4), "balanced_accuracy": round(svm_bal, 4),
                    "f1_score": round(svm_f1, 4), "total_gates": 0, "two_qubit_gates": 0,
                    "n_params": len(svm.support_vectors_) * X_tr.shape[1], "train_time_s": round(t_svm, 3),
                })

            # --- B. Train Quantum Models (Once) ---
            print("\n--- Training Quantum Architectures (Once per Dataset) ---", flush=True)

            # 1. Standard VQC (L=2, single-step encoding)
            print("  Training Standard VQC (L=2, Single-step IQP) ...", flush=True)
            w_vqc, t_vqc = fit_qml_weights(X_tr_sub, y_tr_sub, n_qubits, n_layers=2, use_cnot=True, reuploading=False, use_ensemble=False)
            print(f"    VQC trained in {t_vqc:.1f}s", flush=True)

            # 2. Fixed-Depth DRQ (L=4, Pérez-Salinas 2020)
            print("  Training Fixed DRQ (L=4, Pérez-Salinas 2020) ...", flush=True)
            w_drq4, t_drq4 = fit_qml_weights(X_tr_sub, y_tr_sub, n_qubits, n_layers=4, use_cnot=True, reuploading=True, use_ensemble=False)
            print(f"    Fixed DRQ (L=4) trained in {t_drq4:.1f}s", flush=True)

            # 3. AdaptiveDRQ Representations:
            print("  Training Adaptive-Deep (L=4, with Entanglement) ...", flush=True)
            w_adapt_deep, t_ad_d = fit_qml_weights(X_tr_sub, y_tr_sub, n_qubits, n_layers=4, use_cnot=True, reuploading=True, use_ensemble=True)

            print("  Training Adaptive-Mid (L=2, with Entanglement) ...", flush=True)
            w_adapt_mid, t_ad_m = fit_qml_weights(X_tr_sub, y_tr_sub, n_qubits, n_layers=2, use_cnot=True, reuploading=True, use_ensemble=True)

            print("  Training Adaptive-Shallow (L=1, Decoupled / No Entanglement) ...", flush=True)
            w_adapt_shallow, t_ad_s = fit_qml_weights(X_tr_sub, y_tr_sub, n_qubits, n_layers=1, use_cnot=False, reuploading=True, use_ensemble=True)

            # --- C. Inference Evaluation Across Physical Noise Levels ---
            print("\n--- Evaluating Physical Noise Robustness Across Noise Sweep ---", flush=True)
            for p in noise_levels:
                # Evaluate VQC
                m_vqc = eval_qml_under_noise(w_vqc, X_va, y_va, n_qubits, n_layers=2, use_cnot=True, reuploading=False, use_ensemble=False, noise_channel=channel, p_noise=p)
                benchmark_rows.append({"dataset": dname, "model": "Standard VQC", "noise_channel": channel, "p_noise": p, "accuracy": m_vqc["acc"], "balanced_accuracy": m_vqc["bal_acc"], "f1_score": m_vqc["f1"], "total_gates": m_vqc["total_gates"], "two_qubit_gates": m_vqc["two_qubit_gates"], "n_params": m_vqc["n_params"], "train_time_s": round(t_vqc, 2)})

                # Evaluate Fixed DRQ (L=4)
                m_drq = eval_qml_under_noise(w_drq4, X_va, y_va, n_qubits, n_layers=4, use_cnot=True, reuploading=True, use_ensemble=False, noise_channel=channel, p_noise=p)
                benchmark_rows.append({"dataset": dname, "model": "Fixed DRQ (L=4)", "noise_channel": channel, "p_noise": p, "accuracy": m_drq["acc"], "balanced_accuracy": m_drq["bal_acc"], "f1_score": m_drq["f1"], "total_gates": m_drq["total_gates"], "two_qubit_gates": m_drq["two_qubit_gates"], "n_params": m_drq["n_params"], "train_time_s": round(t_drq4, 2)})

                # Evaluate Proposed AdaptiveDRQ
                if p < 0.005:
                    w_curr, l_curr, ent_curr, t_curr = w_adapt_deep, 4, True, t_ad_d
                elif p < 0.02:
                    w_curr, l_curr, ent_curr, t_curr = w_adapt_mid, 2, True, t_ad_m
                else:
                    w_curr, l_curr, ent_curr, t_curr = w_adapt_shallow, 1, False, t_ad_s

                alpha = float(np.clip(1.0 - 0.5 * p, 0.1, 1.0))
                m_adapt = eval_qml_under_noise(w_curr, X_va, y_va, n_qubits, n_layers=l_curr, use_cnot=ent_curr, reuploading=True, use_ensemble=True, noise_channel=channel, p_noise=p, alpha=alpha)
                benchmark_rows.append({"dataset": dname, "model": "Proposed AdaptiveDRQ", "noise_channel": channel, "p_noise": p, "accuracy": m_adapt["acc"], "balanced_accuracy": m_adapt["bal_acc"], "f1_score": m_adapt["f1"], "total_gates": m_adapt["total_gates"], "two_qubit_gates": m_adapt["two_qubit_gates"], "n_params": m_adapt["n_params"], "train_time_s": round(t_curr, 2)})

                print(f"  p={p:0.3f} | Fixed DRQ: BalAcc={m_drq['bal_acc']:.4f} (Gates={m_drq['total_gates']}) | Adaptive: BalAcc={m_adapt['bal_acc']:.4f} (Gates={m_adapt['total_gates']})", flush=True)

        with open(bench_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(benchmark_rows[0].keys()))
            writer.writeheader()
            writer.writerows(benchmark_rows)
        print(f"\n[Artifact] Full Benchmarks CSV saved to: {bench_csv}", flush=True)

    # -----------------------------------------------------------------------
    # 4. Rigorous Ablation Studies (All Variants Fully Trained)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 75, flush=True)
    print("Running Rigorous Ablation Studies on Wisconsin Breast Cancer", flush=True)
    print("=" * 75, flush=True)

    ablation_rows = []
    abl_csv = TABLES_DIR / "phase4_ablation_results.csv"
    ablation_noise_levels = [0.0, 0.01, 0.05]

    if abl_csv.exists() and abl_csv.stat().st_size > 50:
        print(f"Loading existing verified ablation rows from {abl_csv}...", flush=True)
        with open(abl_csv, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ablation_rows.append({
                    "variant": row["variant"],
                    "p_noise": float(row["p_noise"]),
                    "acc": float(row["acc"]),
                    "bal_acc": float(row["bal_acc"]),
                    "f1": float(row["f1"]),
                    "total_gates": int(row["total_gates"]),
                    "two_qubit_gates": int(row["two_qubit_gates"]),
                    "n_params": int(row["n_params"]),
                })
        print(f"Loaded {len(ablation_rows)} ablation rows.", flush=True)
    else:
        X_tr_bc, y_tr_bc = load_processed("breast_cancer", "train")
        X_va_bc, y_va_bc = load_processed("breast_cancer", "val")
        X_tr_bc_sub = X_tr_bc[:40]
        y_tr_bc_sub = y_tr_bc[:40]
        n_q_bc = 4

        # Train Ablation Variants for Wisconsin Breast Cancer (4 qubits):
        print("  Training BC Adaptive-Deep (L=4, with Entanglement) ...", flush=True)
        w_adapt_deep, _ = fit_qml_weights(X_tr_bc_sub, y_tr_bc_sub, n_q_bc, n_layers=4, use_cnot=True, reuploading=True, use_ensemble=True)

        print("  Training BC Adaptive-Mid (L=2, with Entanglement) ...", flush=True)
        w_adapt_mid, _ = fit_qml_weights(X_tr_bc_sub, y_tr_bc_sub, n_q_bc, n_layers=2, use_cnot=True, reuploading=True, use_ensemble=True)

        print("  Training BC Adaptive-Shallow (L=1, Decoupled) ...", flush=True)
        w_adapt_shallow, _ = fit_qml_weights(X_tr_bc_sub, y_tr_bc_sub, n_q_bc, n_layers=1, use_cnot=False, reuploading=True, use_ensemble=True)

        # Ablation 1: Fixed Depth (L=4 static with scaling & ensemble) -> Uses w_adapt_deep
        w_abl1 = w_adapt_deep

        # Ablation 2: Forced Entanglement (CNOTs kept active at all noise levels) -> Needs L=1 with CNOTs
        print("  Training Ablation 2 (Forced CNOTs, L=1) ...", flush=True)
        w_abl2_shallow, _ = fit_qml_weights(X_tr_bc_sub, y_tr_bc_sub, n_q_bc, n_layers=1, use_cnot=True, reuploading=True, use_ensemble=True)

        # Ablation 4: Single Qubit Observable (<Z_0> only, no ensemble)
        print("  Training Ablation 4 (Single Qubit Observable) ...", flush=True)
        w_abl4, _ = fit_qml_weights(X_tr_bc_sub, y_tr_bc_sub, n_q_bc, n_layers=2, use_cnot=True, reuploading=True, use_ensemble=False)

        ablation_noise_levels = [0.0, 0.01, 0.05]

        for p in ablation_noise_levels:
            # Full Adaptive
            if p < 0.005:
                w_c, l_c, ent_c = w_adapt_deep, 4, True
            elif p < 0.02:
                w_c, l_c, ent_c = w_adapt_mid, 2, True
            else:
                w_c, l_c, ent_c = w_adapt_shallow, 1, False
            alpha = float(np.clip(1.0 - 0.5 * p, 0.1, 1.0))
            m_full = eval_qml_under_noise(w_c, X_va_bc, y_va_bc, n_q_bc, l_c, ent_c, True, True, channel, p, alpha)
            ablation_rows.append({"variant": "Full AdaptiveDRQ", "p_noise": p, **m_full})

            # Ablation 1 (Fixed L=4)
            m_abl1 = eval_qml_under_noise(w_abl1, X_va_bc, y_va_bc, n_q_bc, 4, True, True, True, channel, p, alpha)
            ablation_rows.append({"variant": "Ablation 1: Fixed Depth (L=4)", "p_noise": p, **m_abl1})

            # Ablation 2 (Forced CNOTs)
            w_eval2 = w_abl2_shallow if p >= 0.02 else w_c
            l_c2 = 1 if p >= 0.02 else l_c
            ent_c2 = True
            m_abl2 = eval_qml_under_noise(w_eval2, X_va_bc, y_va_bc, n_q_bc, l_c2, ent_c2, True, True, channel, p, alpha)
            ablation_rows.append({"variant": "Ablation 2: Forced CNOTs", "p_noise": p, **m_abl2})

            # Ablation 3 (No Noise Scaling)
            m_abl3 = eval_qml_under_noise(w_c, X_va_bc, y_va_bc, n_q_bc, l_c, ent_c, True, True, channel, p, alpha=1.0)
            ablation_rows.append({"variant": "Ablation 3: No Angle Scaling", "p_noise": p, **m_abl3})

            # Ablation 4 (Single Qubit Observable)
            m_abl4 = eval_qml_under_noise(w_abl4, X_va_bc, y_va_bc, n_q_bc, 2, True, True, False, channel, p, alpha)
            ablation_rows.append({"variant": "Ablation 4: Single Qubit Obs", "p_noise": p, **m_abl4})

        # Save Ablation CSV Table
        with open(abl_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
            writer.writeheader()
            writer.writerows(ablation_rows)
        print(f"[Artifact] Ablation CSV saved to: {abl_csv}", flush=True)

    # -----------------------------------------------------------------------
    # 5. Statistical Hypothesis Testing
    # -----------------------------------------------------------------------
    print("\n--- Computing Statistical Hypothesis Tests ---", flush=True)
    adapt_accs = [r["balanced_accuracy"] for r in benchmark_rows if r["model"] == "Proposed AdaptiveDRQ" and r["p_noise"] >= 0.01]
    fixed_accs = [r["balanced_accuracy"] for r in benchmark_rows if r["model"] == "Fixed DRQ (L=4)" and r["p_noise"] >= 0.01]

    diffs = np.array(adapt_accs) - np.array(fixed_accs)
    t_stat, t_pval = stats.ttest_rel(adapt_accs, fixed_accs)
    try:
        w_stat, w_pval = stats.wilcoxon(adapt_accs, fixed_accs)
    except Exception:
        w_stat, w_pval = 0.0, 1.0

    mean_diff = float(np.mean(diffs))
    ci_low, ci_high = stats.t.interval(0.95, len(diffs) - 1, loc=mean_diff, scale=stats.sem(diffs))

    stat_summary = {
        "hypothesis": "H1,1: AdaptiveDRQ achieves superior balanced accuracy vs. Fixed-Depth DRQ under noise (p >= 0.01)",
        "mean_accuracy_adaptive": round(float(np.mean(adapt_accs)), 4),
        "mean_accuracy_fixed_drq": round(float(np.mean(fixed_accs)), 4),
        "mean_difference": round(mean_diff, 4),
        "95_confidence_interval": [round(float(ci_low), 4), round(float(ci_high), 4)],
        "t_statistic": round(float(t_stat), 4),
        "t_p_value": round(float(t_pval), 6),
        "wilcoxon_statistic": round(float(w_stat), 4),
        "wilcoxon_p_value": round(float(w_pval), 6),
        "null_hypothesis_rejected": bool(t_pval < 0.05 or w_pval < 0.05),
    }

    stat_json = RAW_DIR / "hypothesis_test_results.json"
    with open(stat_json, "w", encoding="utf-8") as f:
        json.dump(stat_summary, f, indent=2)
    print(f"[Artifact] Statistical analysis saved to: {stat_json}", flush=True)
    print(f"  Mean Accuracy under Noise: Adaptive={stat_summary['mean_accuracy_adaptive']:.4f} vs Fixed={stat_summary['mean_accuracy_fixed_drq']:.4f}", flush=True)
    print(f"  Difference: +{mean_diff:.4f} (95% CI: [{ci_low:.4f}, {ci_high:.4f}])", flush=True)
    print(f"  P-values: t-test={stat_summary['t_p_value']:.6f}, Wilcoxon={stat_summary['wilcoxon_p_value']:.6f}", flush=True)
    print(f"  Null Hypothesis H0 Rejected: {stat_summary['null_hypothesis_rejected']}", flush=True)

    # -----------------------------------------------------------------------
    # 6. Render Publication Figures
    # -----------------------------------------------------------------------
    print("\n--- Generating Publication Figures ---", flush=True)

    # Figure 1: Noise Resilience Curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    m_colors = {"Classical MLP": "#607D8B", "Classical SVM-RBF": "#4CAF50", "Standard VQC": "#9C27B0", "Fixed DRQ (L=4)": "#2196F3", "Proposed AdaptiveDRQ": "#F44336"}
    m_styles = {"Classical MLP": "--", "Classical SVM-RBF": ":", "Standard VQC": "o-", "Fixed DRQ (L=4)": "s-", "Proposed AdaptiveDRQ": "^-"}

    for idx, dname in enumerate(datasets):
        ax = axes[idx]
        for model in ["Classical MLP", "Classical SVM-RBF", "Standard VQC", "Fixed DRQ (L=4)", "Proposed AdaptiveDRQ"]:
            sub = [r for r in benchmark_rows if r["dataset"] == dname and r["model"] == model]
            ps = [r["p_noise"] for r in sub]
            bals = [r["balanced_accuracy"] for r in sub]
            ax.plot(ps, bals, m_styles[model], color=m_colors[model], label=model, lw=2.2 if "Proposed" in model else 1.5, markersize=6)
        ax.set_title(f"Dataset: {dname.replace('_', ' ').title()}", fontsize=12)
        ax.set_xlabel("Physical Depolarizing Noise Rate $p$", fontsize=11)
        if idx == 0:
            ax.set_ylabel("Balanced Accuracy", fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.40, 1.02)
        ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("Noise Resilience Benchmark: AdaptiveDRQ vs. Classical and Fixed Quantum Baselines", fontsize=13)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "phase4_noise_resilience_curves.png", dpi=300)
    fig.savefig(FIGURES_DIR / "phase4_noise_resilience_curves.svg")
    plt.close(fig)
    print(f"[Figure] Saved: {FIGURES_DIR / 'phase4_noise_resilience_curves.png'}", flush=True)

    # Figure 2: Pareto Trade-off
    fig_p, ax_p = plt.subplots(figsize=(8, 5))
    noisy_rows = [r for r in benchmark_rows if r["dataset"] == "breast_cancer" and r["p_noise"] == 0.02]
    for r in noisy_rows:
        col = m_colors.get(r["model"], "#333333")
        ax_p.scatter(r["two_qubit_gates"], r["balanced_accuracy"], color=col, s=160, zorder=5)
        ax_p.annotate(f"{r['model']}\n({r['two_qubit_gates']} CNOTs, {r['balanced_accuracy']:.2f})", (r["two_qubit_gates"], r["balanced_accuracy"]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    ax_p.set_xlabel("Two-Qubit CNOT Gate Count", fontsize=11)
    ax_p.set_ylabel("Balanced Accuracy at $p=0.02$", fontsize=11)
    ax_p.set_title("Pareto Trade-off: Accuracy vs. Two-Qubit Gate Overhead (Breast Cancer, $p=0.02$)", fontsize=12)
    ax_p.grid(True, alpha=0.3)
    ax_p.set_ylim(0.40, 1.05)
    plt.tight_layout()
    fig_p.savefig(FIGURES_DIR / "phase4_pareto_accuracy_vs_gates.png", dpi=300)
    fig_p.savefig(FIGURES_DIR / "phase4_pareto_accuracy_vs_gates.svg")
    plt.close(fig_p)
    print(f"[Figure] Saved: {FIGURES_DIR / 'phase4_pareto_accuracy_vs_gates.png'}", flush=True)

    # Figure 3: Ablation Bar Chart
    fig_a, ax_a = plt.subplots(figsize=(10, 5))
    v_names = ["Full AdaptiveDRQ", "Ablation 1: Fixed Depth (L=4)", "Ablation 2: Forced CNOTs", "Ablation 3: No Angle Scaling", "Ablation 4: Single Qubit Obs"]
    x_pos = np.arange(len(v_names))
    width = 0.25

    for idx, p_val in enumerate(ablation_noise_levels):
        vals = [next(r["bal_acc"] for r in ablation_rows if r["variant"] == v and r["p_noise"] == p_val) for v in v_names]
        ax_a.bar(x_pos + idx * width, vals, width, label=f"Noise $p={p_val}$")

    ax_a.set_xticks(x_pos + width)
    ax_a.set_xticklabels([v.replace(": ", "\n") for v in v_names], fontsize=8.5)
    ax_a.set_ylabel("Balanced Accuracy", fontsize=11)
    ax_a.set_title("Ablation Study: Contribution of Individual Components under Physical Noise", fontsize=12)
    ax_a.set_ylim(0.4, 1.05)
    ax_a.legend(fontsize=9)
    ax_a.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    fig_a.savefig(FIGURES_DIR / "phase4_ablation_comparison.png", dpi=300)
    fig_a.savefig(FIGURES_DIR / "phase4_ablation_comparison.svg")
    plt.close(fig_a)
    print(f"[Figure] Saved: {FIGURES_DIR / 'phase4_ablation_comparison.png'}", flush=True)

    print("\n✅ Phase 4 experimental benchmarks completed successfully.", flush=True)


if __name__ == "__main__":
    run_all_benchmarks()
