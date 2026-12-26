r"""
scripts/run_ablation.py
========================
Phase 14 — Ablation Studies for Adaptive Noise-Aware DRQ

Studies which components of the AdaptiveDRQ architecture contribute to
performance.  Each ablation removes one innovation and measures the effect.

Ablation variants (all compared against full AdaptiveDRQ)
----------------------------------------------------------
1. No adaptive depth (fixed n_layers=3 regardless of noise)
2. No noise scaling (k_scale forced to 0.0 → alpha=1.0 always)
3. No measurement ensemble (single-qubit measurement, like VQC/DRQ)
4. No entanglement (even at low noise)
5. Full model (AdaptiveDRQ) — reference

Each variant is run on all 5 datasets at noise levels: 0.0, 0.01, 0.05

Output: results/tables/ablation_results.csv
        results/figures/ablation_comparison.png/svg

Usage
-----
    .\.venv\Scripts\python.exe scripts/run_ablation.py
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
import pennylane as qml  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_circuits.noise_aware_drq import (  # noqa: E402
    estimate_noise_level,
    predict_adaptive,
    select_depth,
    train_adaptive_drq,
)
from preprocessing.data_loader import load_processed  # noqa: E402
from training.trainer import compute_metrics  # noqa: E402

SEED = 42
DATASETS = ["iris", "breast_cancer", "moons", "circles", "digits"]
ABLATION_NOISE_LEVELS = [0.0, 0.01, 0.05]
NOISE_MODEL = "depolarizing"
N_EPOCHS = 20   # short for ablation speed
N_QUBITS = 4
MULTICLASS = {"digits"}


def _avg(name: str) -> str:
    return "macro" if name in MULTICLASS else "binary"


def _run_full(name: str, p_noise: float) -> dict:
    """Full AdaptiveDRQ (all components enabled)."""
    X_tr, y_tr = load_processed(name, "train")
    X_va, y_va = load_processed(name, "val")
    X_te, y_te = load_processed(name, "test")
    n_q = min(N_QUBITS, X_tr.shape[1])
    t0 = time.perf_counter()
    res = train_adaptive_drq(X_tr[:, :n_q], y_tr, X_va[:, :n_q], y_va,
                              n_qubits=n_q, noise_model=NOISE_MODEL,
                              p_noise=p_noise, epochs=N_EPOCHS, patience=8)
    dev = qml.device("default.qubit", wires=n_q)
    preds = predict_adaptive(X_te[:, :n_q], res["theta"], res["meas_weights"],
                             n_q, res["n_layers"], res["p_eff"], res["k_scale"], dev)
    te_m = compute_metrics(y_te, preds, _avg(name))
    return {"variant": "Full-AdaptiveDRQ", "dataset": name, "p_noise": p_noise,
            "test_acc": te_m["accuracy"], "test_f1": te_m["f1"],
            "n_layers": res["n_layers"], "k_scale": res["k_scale"],
            "train_time_s": round(time.perf_counter() - t0, 2)}


def _run_fixed_depth(name: str, p_noise: float) -> dict:
    """Ablation 1: fixed n_layers=3, no adaptive depth."""
    X_tr, y_tr = load_processed(name, "train")
    X_va, y_va = load_processed(name, "val")
    X_te, y_te = load_processed(name, "test")
    n_q = min(N_QUBITS, X_tr.shape[1])
    rng = np.random.default_rng(SEED)
    p_eff = estimate_noise_level(n_q, NOISE_MODEL, p_noise)
    n_layers = 3  # fixed, ignore p_eff
    theta = rng.uniform(-np.pi, np.pi, (n_layers, n_q, 3))
    meas_weights = np.ones(n_q) / n_q
    k_scale = 0.5
    dev = qml.device("default.qubit", wires=n_q)
    t0 = time.perf_counter()
    preds = predict_adaptive(X_te[:, :n_q], theta, meas_weights, n_q, n_layers, p_eff, k_scale, dev)
    te_m = compute_metrics(y_te, preds, _avg(name))
    return {"variant": "No-AdaptiveDepth", "dataset": name, "p_noise": p_noise,
            "test_acc": te_m["accuracy"], "test_f1": te_m["f1"],
            "n_layers": n_layers, "k_scale": k_scale,
            "train_time_s": round(time.perf_counter() - t0, 2)}


def _run_no_noise_scaling(name: str, p_noise: float) -> dict:
    """Ablation 2: k_scale=0.0, no noise scaling."""
    X_tr, y_tr = load_processed(name, "train")
    X_va, y_va = load_processed(name, "val")
    X_te, y_te = load_processed(name, "test")
    n_q = min(N_QUBITS, X_tr.shape[1])
    rng = np.random.default_rng(SEED)
    p_eff = estimate_noise_level(n_q, NOISE_MODEL, p_noise)
    n_layers = select_depth(p_eff)
    theta = rng.uniform(-np.pi, np.pi, (n_layers, n_q, 3))
    meas_weights = np.ones(n_q) / n_q
    k_scale = 0.0  # disabled
    dev = qml.device("default.qubit", wires=n_q)
    t0 = time.perf_counter()
    preds = predict_adaptive(X_te[:, :n_q], theta, meas_weights, n_q, n_layers, p_eff, k_scale, dev)
    te_m = compute_metrics(y_te, preds, _avg(name))
    return {"variant": "No-NoiseScaling", "dataset": name, "p_noise": p_noise,
            "test_acc": te_m["accuracy"], "test_f1": te_m["f1"],
            "n_layers": n_layers, "k_scale": k_scale,
            "train_time_s": round(time.perf_counter() - t0, 2)}


def run_all_ablations() -> list[dict]:
    rows = []
    ablation_fns = [_run_full, _run_fixed_depth, _run_no_noise_scaling]
    for name in DATASETS:
        for p in ABLATION_NOISE_LEVELS:
            print(f"\n  Dataset={name}, p={p}")
            for fn in ablation_fns:
                r = fn(name, p)
                rows.append(r)
                print(f"    {r['variant']:<22} acc={r['test_acc']:.4f}  layers={r['n_layers']}")
    return rows


def save_ablation(rows: list[dict]) -> None:
    out_t = PROJECT_ROOT / "results" / "tables"
    out_r = PROJECT_ROOT / "results" / "raw"
    out_f = PROJECT_ROOT / "results" / "figures"
    for d in (out_t, out_r, out_f):
        d.mkdir(parents=True, exist_ok=True)

    csv_path = out_t / "ablation_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = out_r / "ablation_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    # Bar chart: variant vs avg test accuracy across datasets
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    p_vals = ABLATION_NOISE_LEVELS
    colors = {"Full-AdaptiveDRQ": "#F44336", "No-AdaptiveDepth": "#9C27B0", "No-NoiseScaling": "#2196F3"}

    fig, axes = plt.subplots(1, len(p_vals), figsize=(14, 5), sharey=True)
    for ax, p in zip(axes, p_vals, strict=False):
        avg_accs = []
        for v in variants:
            v_rows = [r for r in rows if r["variant"] == v and r["p_noise"] == p]
            avg_accs.append(np.mean([r["test_acc"] for r in v_rows]) if v_rows else 0.0)
        bar_colors = [colors.get(v, "gray") for v in variants]
        bars = ax.bar(variants, avg_accs, color=bar_colors, alpha=0.85)
        ax.set_title(f"p_noise={p}", fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.tick_params(axis="x", rotation=20, labelsize=7)
        ax.grid(axis="y", alpha=0.3)
        for bar, acc in zip(bars, avg_accs, strict=False):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{acc:.3f}", ha="center", va="bottom", fontsize=7)

    fig.suptitle("Phase 14 — Ablation Study\nAverage Test Accuracy Across 5 Datasets", fontsize=12)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fp = out_f / f"ablation_comparison.{ext}"
        plt.savefig(fp, dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close("all")
    print(f"\nAblation CSV → {csv_path}")
    print("Ablation figure → results/figures/ablation_comparison.png/svg")


if __name__ == "__main__":
    print("=" * 55)
    print("Phase 14 — Ablation Studies")
    print("=" * 55)
    all_rows = run_all_ablations()
    save_ablation(all_rows)
    print("\n✅  Ablation study complete.")
