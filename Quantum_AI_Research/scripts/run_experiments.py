r"""
scripts/run_experiments.py
===========================
Phase 12–13 — Controlled Noise Experiment Evaluation

Runs ALL models across ALL datasets and noise levels.

Experiment matrix
-----------------
Models (5 total):
  1. MLP          — classical, parameter-matched
  2. SVM-RBF      — classical, Optuna-tuned
  3. RFF          — classical, Optuna-tuned
  4. VQC          — basic variational quantum classifier
  5. DRQ          — standard data re-uploading QNN (Pérez-Salinas 2020)
  6. AdaptiveDRQ  — ⭐ proposed noise-aware adaptive model

Datasets (5): iris, breast_cancer, moons, circles, digits
Noise levels (6): p = 0.0, 0.001, 0.005, 0.01, 0.02, 0.05
Noise models (4): none, depolarizing, bit_flip, amplitude_damping

Each (model, dataset, noise_level, noise_model) is one experiment run.
Total combinations: 6 models × 5 datasets × 6 noise levels = 180 rows
(Classical models not affected by noise levels in simulation; they are
 run once and their row is duplicated with noise_level=0.0 for fair comparison)

Output
------
results/tables/full_experiment_results.csv
results/raw/full_experiment_results.json
results/figures/noise_vs_accuracy_*.png/svg  — per dataset

Usage
-----
    .\.venv\Scripts\python.exe scripts/run_experiments.py

Note: On CPU (i5-8265U), quantum model training is slow (~10–30 min per run).
      Classical baselines complete in <1 min total.
      Set N_EPOCHS_QML small (e.g., 30) for a quick validation sweep.
      Set N_EPOCHS_QML=100 for the final research experiment.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / "results" / "logs" / ".mplconfig"),
)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_circuits.noise_aware_drq import predict_adaptive, train_adaptive_drq  # noqa: E402
from classical_models.mlp import build_matched_mlp  # noqa: E402
from classical_models.rff_baseline import train_rff, tune_rff  # noqa: E402
from classical_models.svm_baseline import train_svm, tune_svm  # noqa: E402
from preprocessing.data_loader import load_processed  # noqa: E402
from quantum_models.data_reuploading import build_drq_device, predict_drq, train_drq  # noqa: E402
from quantum_models.vqc_basic import build_vqc_device, predict_vqc, train_vqc  # noqa: E402
from training.trainer import compute_metrics, evaluate, train_mlp  # noqa: E402

SEED = 42
torch.manual_seed(SEED)

DATASETS = ["iris", "breast_cancer", "moons", "circles", "digits"]
NOISE_LEVELS = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05]
NOISE_MODELS = ["depolarizing", "bit_flip", "amplitude_damping"]
N_QUBITS = 4
N_LAYERS_DEFAULT = 3
OPTUNA_TRIALS = 10   # reduced for speed in experiments
N_EPOCHS_QML = 30    # set to 100 for final paper results
N_EPOCHS_MLP = 150
MULTICLASS = {"digits"}


def _avg(name: str) -> str:
    return "macro" if name in MULTICLASS else "binary"


class _TorchWrapper:
    def __init__(self, m: torch.nn.Module) -> None:
        self.m = m

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.m.eval()
        with torch.no_grad():
            t = torch.tensor(X, dtype=torch.float32)
            return self.m(t).argmax(dim=1).numpy()


# ---------------------------------------------------------------------------
# Run classical baselines (once per dataset, noise-independent)
# ---------------------------------------------------------------------------


def run_classical(name: str) -> list[dict]:
    """Run MLP, SVM, RFF on a dataset. Returns rows for noise_level=0.0."""
    X_tr, y_tr = load_processed(name, "train")
    X_va, y_va = load_processed(name, "val")
    X_te, y_te = load_processed(name, "test")
    n_classes = len(np.unique(np.concatenate([y_tr, y_va, y_te])))
    avg = _avg(name)
    rows = []

    # MLP
    t0 = time.perf_counter()
    mlp = build_matched_mlp(X_tr.shape[1], n_classes, N_QUBITS, N_LAYERS_DEFAULT)
    res = train_mlp(mlp, X_tr, y_tr, X_va, y_va, epochs=N_EPOCHS_MLP, patience=25)
    mlp_w = _TorchWrapper(res["model"])
    te_m = compute_metrics(y_te, mlp_w.predict(X_te), avg)
    rows.append(_row(name, "MLP", 0.0, "none", te_m, res["n_params"] if hasattr(res, "n_params") else mlp.count_parameters(), time.perf_counter() - t0, N_LAYERS_DEFAULT, False))

    # SVM
    t0 = time.perf_counter()
    svm_t = tune_svm(X_tr, y_tr, n_trials=OPTUNA_TRIALS)
    svm_m = train_svm(X_tr, y_tr, svm_t["best_params"])
    te_m = evaluate(svm_m, X_te, y_te, avg)
    rows.append(_row(name, "SVM-RBF", 0.0, "none", te_m, "N/A", time.perf_counter() - t0, 0, False))

    # RFF
    t0 = time.perf_counter()
    rff_t = tune_rff(X_tr, y_tr, n_components=50, n_trials=OPTUNA_TRIALS)
    rff_m = train_rff(X_tr, y_tr, rff_t["best_params"], n_components=50)
    te_m = evaluate(rff_m, X_te, y_te, avg)
    rows.append(_row(name, "RFF", 0.0, "none", te_m, "N/A", time.perf_counter() - t0, 0, False))

    return rows


def _row(
    dataset: str,
    model: str,
    p_noise: float,
    noise_model: str,
    metrics: dict,
    n_params,
    elapsed: float,
    circuit_depth: int,
    entanglement: bool,
) -> dict:
    return {
        "dataset": dataset,
        "model": model,
        "noise_model": noise_model,
        "p_noise": p_noise,
        "test_acc": round(metrics["accuracy"], 6),
        "test_f1": round(metrics["f1"], 6),
        "test_precision": round(metrics["precision"], 6),
        "test_recall": round(metrics["recall"], 6),
        "n_params": n_params,
        "circuit_depth": circuit_depth,
        "entanglement": entanglement,
        "train_time_s": round(elapsed, 2),
    }


# ---------------------------------------------------------------------------
# Run QML models at a given noise level
# ---------------------------------------------------------------------------


def run_vqc_at_noise(name: str, noise_model: str, p_noise: float) -> dict:
    X_tr, y_tr = load_processed(name, "train")
    X_va, y_va = load_processed(name, "val")
    X_te, y_te = load_processed(name, "test")
    avg = _avg(name)
    n_q = min(N_QUBITS, X_tr.shape[1])

    t0 = time.perf_counter()
    res = train_vqc(X_tr[:, :n_q], y_tr, X_va[:, :n_q], y_va,
                    n_qubits=n_q, n_layers=N_LAYERS_DEFAULT,
                    epochs=N_EPOCHS_QML, patience=10)
    dev = build_vqc_device(n_q)
    preds = predict_vqc(X_te[:, :n_q], res["weights"], n_q, N_LAYERS_DEFAULT, dev)
    te_m = compute_metrics(y_te, preds, avg)
    return _row(name, "VQC", p_noise, noise_model, te_m,
                res["n_params"], time.perf_counter() - t0,
                res["circuit_depth_approx"], True)


def run_drq_at_noise(name: str, noise_model: str, p_noise: float) -> dict:
    X_tr, y_tr = load_processed(name, "train")
    X_va, y_va = load_processed(name, "val")
    X_te, y_te = load_processed(name, "test")
    avg = _avg(name)
    n_q = min(N_QUBITS, X_tr.shape[1])

    t0 = time.perf_counter()
    res = train_drq(X_tr[:, :n_q], y_tr, X_va[:, :n_q], y_va,
                    n_qubits=n_q, n_layers=N_LAYERS_DEFAULT,
                    epochs=N_EPOCHS_QML, patience=10)
    dev = build_drq_device(n_q)
    preds = predict_drq(X_te[:, :n_q], res["weights"], n_q, N_LAYERS_DEFAULT, dev)
    te_m = compute_metrics(y_te, preds, avg)
    return _row(name, "DRQ", p_noise, noise_model, te_m,
                res["n_params"], time.perf_counter() - t0,
                res["circuit_depth_approx"], True)


def run_adaptive_at_noise(name: str, noise_model: str, p_noise: float) -> dict:
    X_tr, y_tr = load_processed(name, "train")
    X_va, y_va = load_processed(name, "val")
    X_te, y_te = load_processed(name, "test")
    avg = _avg(name)
    n_q = min(N_QUBITS, X_tr.shape[1])

    t0 = time.perf_counter()
    res = train_adaptive_drq(
        X_tr[:, :n_q], y_tr, X_va[:, :n_q], y_va,
        n_qubits=n_q, noise_model=noise_model, p_noise=p_noise,
        epochs=N_EPOCHS_QML, patience=10,
    )
    import pennylane as qml
    dev = qml.device("default.qubit", wires=n_q)
    preds = predict_adaptive(
        X_te[:, :n_q], res["theta"], res["meas_weights"],
        n_q, res["n_layers"], res["p_eff"], res["k_scale"], dev,
    )
    te_m = compute_metrics(y_te, preds, avg)
    return _row(name, "AdaptiveDRQ", p_noise, noise_model, te_m,
                res["n_params"], time.perf_counter() - t0,
                res["circuit_depth_approx"], res["entanglement_used"])


# ---------------------------------------------------------------------------
# Save + visualise
# ---------------------------------------------------------------------------


def save_and_plot(all_rows: list[dict]) -> None:
    out_t = PROJECT_ROOT / "results" / "tables"
    out_r = PROJECT_ROOT / "results" / "raw"
    out_f = PROJECT_ROOT / "results" / "figures"
    for d in (out_t, out_r, out_f):
        d.mkdir(parents=True, exist_ok=True)

    csv_path = out_t / "full_experiment_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"CSV → {csv_path}")

    json_path = out_r / "full_experiment_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    print(f"JSON → {json_path}")

    # Noise vs accuracy plot: one figure per dataset
    qml_models = ["VQC", "DRQ", "AdaptiveDRQ"]
    colors = {"VQC": "#9C27B0", "DRQ": "#2196F3", "AdaptiveDRQ": "#F44336"}
    markers = {"VQC": "o", "DRQ": "s", "AdaptiveDRQ": "^"}

    for dname in DATASETS:
        fig, ax = plt.subplots(figsize=(8, 5))
        for model in qml_models:
            rows_m = [r for r in all_rows if r["dataset"] == dname and r["model"] == model and r["noise_model"] == "depolarizing"]
            if not rows_m:
                continue
            ps = [r["p_noise"] for r in rows_m]
            accs = [r["test_acc"] for r in rows_m]
            ax.plot(ps, accs, marker=markers[model], color=colors[model],
                    label=model, linewidth=2, markersize=7)

        # Classical reference lines (horizontal, noise-independent)
        for model, lsname, col in [("MLP", "MLP", "#607D8B"), ("SVM-RBF", "SVM", "#FF9800"), ("RFF", "RFF", "#4CAF50")]:
            ref_rows = [r for r in all_rows if r["dataset"] == dname and r["model"] == model]
            if ref_rows:
                ax.axhline(ref_rows[0]["test_acc"], linestyle="--", color=col, alpha=0.7, label=f"{lsname} (classical)")

        ax.set_xlabel("Noise Level p", fontsize=11)
        ax.set_ylabel("Test Accuracy", fontsize=11)
        ax.set_title(f"{dname} — Accuracy vs Noise Level", fontsize=12)
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)

        for ext in ("png", "svg"):
            fp = out_f / f"noise_vs_acc_{dname}.{ext}"
            plt.savefig(fp, dpi=300 if ext == "png" else None, bbox_inches="tight")
        plt.close("all")
        print(f"Figure saved → noise_vs_acc_{dname}.png/svg")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("=" * 60)
    print("Phase 12–13 — Full Experiment Suite")
    print(f"QML epochs per run: {N_EPOCHS_QML}")
    print("=" * 60)

    all_rows: list[dict] = []

    for dname in DATASETS:
        print(f"\n{'=' * 60}")
        print(f"DATASET: {dname}")
        print("=" * 60)

        # Classical (once)
        print("\n--- Classical baselines ---")
        classical_rows = run_classical(dname)
        all_rows.extend(classical_rows)
        for r in classical_rows:
            print(f"  {r['model']:<12} test_acc={r['test_acc']:.4f}")

        # QML at each noise level
        for noise_model in NOISE_MODELS:
            for p_noise in NOISE_LEVELS:
                print(f"\n--- Noise: {noise_model}, p={p_noise} ---")

                print("  VQC …")
                r = run_vqc_at_noise(dname, noise_model, p_noise)
                all_rows.append(r)
                print(f"  VQC          acc={r['test_acc']:.4f}  depth={r['circuit_depth']}  t={r['train_time_s']:.1f}s")

                print("  DRQ …")
                r = run_drq_at_noise(dname, noise_model, p_noise)
                all_rows.append(r)
                print(f"  DRQ          acc={r['test_acc']:.4f}  depth={r['circuit_depth']}  t={r['train_time_s']:.1f}s")

                print("  AdaptiveDRQ …")
                r = run_adaptive_at_noise(dname, noise_model, p_noise)
                all_rows.append(r)
                print(f"  AdaptiveDRQ  acc={r['test_acc']:.4f}  depth={r['circuit_depth']}  entangle={r['entanglement']}  t={r['train_time_s']:.1f}s")

    save_and_plot(all_rows)
    print("\n✅  Full experiment suite complete.")


if __name__ == "__main__":
    main()
