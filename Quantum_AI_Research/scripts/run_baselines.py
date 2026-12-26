r"""
scripts/run_baselines.py
=========================
Phase 9 — Run all classical baseline models on all 5 datasets.

Models
------
1. MLP (PyTorch)      — parameter-matched to a 4-qubit 3-layer QNN
2. RBF-SVM            — Optuna-tuned (20 trials, 5-fold CV)
3. RFF classifier     — Random Fourier Features + LogisticRegression, Optuna-tuned

Datasets: iris, breast_cancer, moons, circles, digits (all preprocessed to [0,π])

Output
------
results/tables/classical_baselines.csv    — full results table
results/raw/classical_baselines.json      — full results with hyperparameters
results/figures/classical_baselines_acc.png/svg — accuracy comparison bar chart

Usage
-----
    .\.venv\Scripts\python.exe scripts/run_baselines.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

# --- path setup ---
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

from classical_models.mlp import build_matched_mlp  # noqa: E402
from classical_models.rff_baseline import train_rff, tune_rff  # noqa: E402
from classical_models.svm_baseline import train_svm, tune_svm  # noqa: E402
from preprocessing.data_loader import load_processed  # noqa: E402
from training.trainer import compute_metrics, evaluate, train_mlp  # noqa: E402

SEED = 42
torch.manual_seed(SEED)
np.random.default_rng(SEED)

DATASETS = ["iris", "breast_cancer", "moons", "circles", "digits"]
N_QUBITS = 4
N_LAYERS = 3
OPTUNA_TRIALS = 20

# Multi-class datasets need macro averaging
MULTICLASS = {"digits"}  # all others are binary


def _average(name: str) -> str:
    return "macro" if name in MULTICLASS else "binary"


def run_dataset(name: str) -> list[dict]:
    """Run all 3 baselines on one dataset. Returns list of result dicts."""
    print(f"\n{'=' * 55}")
    print(f"Dataset: {name}")
    print("=" * 55)

    X_train, y_train = load_processed(name, "train")
    X_val, y_val = load_processed(name, "val")
    X_test, y_test = load_processed(name, "test")

    n_classes = len(np.unique(np.concatenate([y_train, y_val, y_test])))
    input_dim = X_train.shape[1]
    avg = _average(name)
    rows = []

    # ------------------------------------------------------------------ #
    # Model 1 — MLP                                                       #
    # ------------------------------------------------------------------ #
    print("\n[1/3] MLP (PyTorch) …")
    t0 = time.perf_counter()
    mlp = build_matched_mlp(input_dim, n_classes, N_QUBITS, N_LAYERS)
    n_params = mlp.count_parameters()
    train_result = train_mlp(
        mlp, X_train, y_train, X_val, y_val,
        lr=1e-2, epochs=300, batch_size=32, patience=30,
    )
    mlp = train_result["model"]

    class _TorchWrapper:
        def __init__(self, m: torch.nn.Module) -> None:
            self.m = m

        def predict(self, X: np.ndarray) -> np.ndarray:
            self.m.eval()
            with torch.no_grad():
                t = torch.tensor(X, dtype=torch.float32)
                return self.m(t).argmax(dim=1).numpy()

    wrapper = _TorchWrapper(mlp)
    train_metrics = compute_metrics(y_train, wrapper.predict(X_train), avg)
    val_metrics = evaluate(wrapper, X_val, y_val, avg)
    test_metrics = evaluate(wrapper, X_test, y_test, avg)
    elapsed = time.perf_counter() - t0

    rows.append({
        "dataset": name, "model": "MLP",
        "n_params": n_params,
        "train_acc": train_metrics["accuracy"],
        "val_acc": val_metrics["accuracy"],
        "test_acc": test_metrics["accuracy"],
        "test_f1": test_metrics["f1"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "best_val_acc": train_result["best_val_acc"],
        "epochs_run": train_result["epochs_run"],
        "train_time_s": round(elapsed, 3),
        "hyperparams": json.dumps({"lr": 1e-2, "epochs": train_result["epochs_run"]}),
    })
    print(f"  train_acc={train_metrics['accuracy']:.4f}  "
          f"val_acc={val_metrics['accuracy']:.4f}  "
          f"test_acc={test_metrics['accuracy']:.4f}  "
          f"[{elapsed:.1f}s, {n_params} params]")

    # ------------------------------------------------------------------ #
    # Model 2 — RBF-SVM                                                   #
    # ------------------------------------------------------------------ #
    print("[2/3] RBF-SVM (Optuna, 20 trials) …")
    t0 = time.perf_counter()
    svm_tune = tune_svm(X_train, y_train, n_trials=OPTUNA_TRIALS)
    svm_model = train_svm(X_train, y_train, svm_tune["best_params"])
    elapsed = time.perf_counter() - t0

    train_metrics = compute_metrics(y_train, svm_model.predict(X_train), avg)
    val_metrics = evaluate(svm_model, X_val, y_val, avg)
    test_metrics = evaluate(svm_model, X_test, y_test, avg)

    rows.append({
        "dataset": name, "model": "SVM-RBF",
        "n_params": "N/A",
        "train_acc": train_metrics["accuracy"],
        "val_acc": val_metrics["accuracy"],
        "test_acc": test_metrics["accuracy"],
        "test_f1": test_metrics["f1"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "best_val_acc": svm_tune["best_cv_accuracy"],
        "epochs_run": OPTUNA_TRIALS,
        "train_time_s": round(elapsed, 3),
        "hyperparams": json.dumps(svm_tune["best_params"]),
    })
    print(f"  train_acc={train_metrics['accuracy']:.4f}  "
          f"val_acc={val_metrics['accuracy']:.4f}  "
          f"test_acc={test_metrics['accuracy']:.4f}  "
          f"[{elapsed:.1f}s]  best_params={svm_tune['best_params']}")

    # ------------------------------------------------------------------ #
    # Model 3 — Random Fourier Features                                   #
    # ------------------------------------------------------------------ #
    print("[3/3] RFF Classifier (Optuna, 20 trials) …")
    t0 = time.perf_counter()
    rff_tune = tune_rff(X_train, y_train, n_components=50, n_trials=OPTUNA_TRIALS)
    rff_model = train_rff(X_train, y_train, rff_tune["best_params"], n_components=50)
    elapsed = time.perf_counter() - t0

    train_metrics = compute_metrics(y_train, rff_model.predict(X_train), avg)
    val_metrics = evaluate(rff_model, X_val, y_val, avg)
    test_metrics = evaluate(rff_model, X_test, y_test, avg)

    rows.append({
        "dataset": name, "model": "RFF",
        "n_params": "N/A",
        "train_acc": train_metrics["accuracy"],
        "val_acc": val_metrics["accuracy"],
        "test_acc": test_metrics["accuracy"],
        "test_f1": test_metrics["f1"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "best_val_acc": rff_tune["best_cv_accuracy"],
        "epochs_run": OPTUNA_TRIALS,
        "train_time_s": round(elapsed, 3),
        "hyperparams": json.dumps(rff_tune["best_params"]),
    })
    print(f"  train_acc={train_metrics['accuracy']:.4f}  "
          f"val_acc={val_metrics['accuracy']:.4f}  "
          f"test_acc={test_metrics['accuracy']:.4f}  "
          f"[{elapsed:.1f}s]  best_params={rff_tune['best_params']}")

    return rows


def save_results(all_rows: list[dict]) -> None:
    """Save CSV, JSON and bar chart."""
    out_tables = PROJECT_ROOT / "results" / "tables"
    out_raw = PROJECT_ROOT / "results" / "raw"
    out_fig = PROJECT_ROOT / "results" / "figures"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_raw.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    # --- CSV ---
    csv_path = out_tables / "classical_baselines.csv"
    fieldnames = list(all_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nCSV saved → {csv_path}")

    # --- JSON ---
    json_path = out_raw / "classical_baselines.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    print(f"JSON saved → {json_path}")

    # --- Bar chart ---
    models = ["MLP", "SVM-RBF", "RFF"]
    model_colors = {"MLP": "#2196F3", "SVM-RBF": "#FF5722", "RFF": "#4CAF50"}
    acc_matrix: dict[str, dict[str, float]] = {d: {} for d in DATASETS}
    for row in all_rows:
        acc_matrix[row["dataset"]][row["model"]] = row["test_acc"]

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(16, 5), sharey=True)
    for ax, dname in zip(axes, DATASETS, strict=False):
        accs = [acc_matrix[dname].get(m, 0.0) for m in models]
        bars = ax.bar(models, accs, color=[model_colors[m] for m in models], alpha=0.85)
        ax.set_title(dname, fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Test Accuracy" if dname == DATASETS[0] else "")
        ax.grid(axis="y", alpha=0.3)
        for bar, acc in zip(bars, accs, strict=False):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{acc:.3f}",
                ha="center", va="bottom", fontsize=8,
            )

    fig.suptitle(
        "Phase 9 — Classical Baseline Test Accuracy\n"
        "MLP (parameter-matched) | SVM-RBF (Optuna) | RFF (Optuna)",
        fontsize=12,
    )
    plt.tight_layout()
    for ext in ("png", "svg"):
        fp = out_fig / f"classical_baselines_acc.{ext}"
        plt.savefig(fp, dpi=300 if ext == "png" else None, bbox_inches="tight")
        print(f"Figure saved → {fp}")
    plt.close("all")


def main() -> None:
    print("=" * 55)
    print("Phase 9 — Classical Baseline Experiments")
    print(f"Datasets: {DATASETS}")
    print(f"Optuna trials: {OPTUNA_TRIALS}")
    print("=" * 55)

    all_rows: list[dict] = []
    for name in DATASETS:
        rows = run_dataset(name)
        all_rows.extend(rows)

    save_results(all_rows)

    print("\n" + "=" * 55)
    print("PHASE 9 COMPLETE")
    print("=" * 55)
    print(f"\n{'Dataset':<18} {'Model':<10} {'Test Acc':>10} {'Test F1':>10} {'Time(s)':>10}")
    print("-" * 60)
    for row in all_rows:
        print(
            f"{row['dataset']:<18} {row['model']:<10} "
            f"{row['test_acc']:>10.4f} {row['test_f1']:>10.4f} "
            f"{row['train_time_s']:>10.1f}"
        )


if __name__ == "__main__":
    main()
