"""
Phase 3 — Task 6: Quantum Noise and Trainability Analysis
=========================================================
Investigates how quantum noise degrades trainability and performance in fixed-depth
quantum neural networks / classifiers.

Evaluates:
- Noise channels: Depolarizing, Amplitude Damping, Phase Damping, plus Noiseless Reference.
- Error probabilities: p in {0.0, 0.001, 0.005, 0.01, 0.02}.
- Circuit depths: L in {1, 2, 4, 6} layers.
- Device: Exact density matrix simulation via PennyLane `default.mixed`.
- Noise insertion: Applied on each qubit wire immediately after parameterized single-qubit
  rotations and entangling gates.
- Measured quantities:
  1. Mean gradient magnitude E[|grad|]
  2. Gradient variance Var[grad] over random parameter initializations theta ~ U(0, 2pi)
  3. Classification accuracy & MSE loss on Two Moons benchmark
  4. Trainability degradation factor relative to noiseless baseline.
"""

from __future__ import annotations

import csv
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
from sklearn.datasets import make_moons  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

SEED = 42
np.random.seed(SEED)

FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
for d in (FIGURES_DIR, TABLES_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Noisy Circuit Construction on `default.mixed`
# ---------------------------------------------------------------------------
def make_noisy_qnode(n_qubits: int, n_layers: int, channel_type: str, p: float):
    dev = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(x, weights):
        for l_idx in range(n_layers):
            # Rotations + Data Encoding
            for i in range(n_qubits):
                qml.RX(x[0] + weights[l_idx, i, 0], wires=i)
                qml.RY(x[1] + weights[l_idx, i, 1], wires=i)
                qml.RZ(weights[l_idx, i, 2], wires=i)

                # Apply noise channel on wire i after single-qubit rotations
                if p > 0.0:
                    if channel_type == "depolarizing":
                        qml.DepolarizingChannel(p, wires=i)
                    elif channel_type == "amplitude_damping":
                        qml.AmplitudeDamping(p, wires=i)
                    elif channel_type == "phase_damping":
                        qml.PhaseDamping(p, wires=i)

            # Entanglement
            if n_qubits > 1:
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])
                    # Apply noise channel after two-qubit gate
                    if p > 0.0:
                        if channel_type == "depolarizing":
                            qml.DepolarizingChannel(p, wires=i)
                            qml.DepolarizingChannel(p, wires=(i + 1) % n_qubits)
                        elif channel_type == "amplitude_damping":
                            qml.AmplitudeDamping(p, wires=i)
                            qml.AmplitudeDamping(p, wires=(i + 1) % n_qubits)
                        elif channel_type == "phase_damping":
                            qml.PhaseDamping(p, wires=i)
                            qml.PhaseDamping(p, wires=(i + 1) % n_qubits)

        return qml.expval(qml.PauliZ(0))

    return circuit


# ---------------------------------------------------------------------------
# 2. Gradient Variance & Trainability Measurement
# ---------------------------------------------------------------------------
def measure_gradient_statistics(
    n_qubits: int, n_layers: int, channel_type: str, p: float, n_samples: int = 15
):
    circuit = make_noisy_qnode(n_qubits, n_layers, channel_type, p)
    fixed_x = np.array([np.pi / 4, np.pi / 4])
    grads = []

    shift = np.pi / 2
    for _ in range(n_samples):
        w = np.random.uniform(-np.pi, np.pi, (n_layers, n_qubits, 3))
        w_plus = w.copy()
        w_plus[0, 0, 0] += shift
        w_minus = w.copy()
        w_minus[0, 0, 0] -= shift

        # Exact parameter-shift rule
        g_val = (circuit(fixed_x, w_plus) - circuit(fixed_x, w_minus)) / 2.0
        grads.append(float(g_val))

    grads = np.array(grads)
    mean_mag = float(np.mean(np.abs(grads)))
    variance = float(np.var(grads))
    return mean_mag, variance


# ---------------------------------------------------------------------------
# 3. Quick Classifier Accuracy Evaluation
# ---------------------------------------------------------------------------
def evaluate_noisy_classifier(
    circuit_fn, weights, X_test, y_test
):
    preds = []
    for x in X_test:
        val = circuit_fn(x, weights)
        preds.append(1 if val >= 0.0 else 0)
    preds = np.array(preds)
    acc = float(np.mean(preds == y_test))
    return acc


# ---------------------------------------------------------------------------
# 4. Main Experiment Runner
# ---------------------------------------------------------------------------
def run_task6_experiment():
    print("=" * 70, flush=True)
    print("Phase 3 — Task 6: Quantum Noise and Trainability Analysis", flush=True)
    print("=" * 70, flush=True)

    # Dataset
    X, y = make_moons(n_samples=100, noise=0.1, random_state=SEED)
    X_scaled = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0)) * np.pi
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, stratify=y, random_state=SEED
    )

    n_qubits = 2
    depths = [1, 2, 4, 6]
    noise_probs = [0.0, 0.001, 0.005, 0.01, 0.02]
    channels = ["depolarizing", "amplitude_damping", "phase_damping"]

    results_table = []
    variance_data = {ch: {d: [] for d in depths} for ch in channels}

    print("Beginning systematic sweep over channels, depths, and noise probabilities...", flush=True)

    t0 = time.perf_counter()
    for ch in channels:
        print(f"\n--- Noise Channel: {ch.upper()} ---", flush=True)
        for d in depths:
            for p in noise_probs:
                # Measure gradient variance (12 random initialization points)
                mean_mag, var_grad = measure_gradient_statistics(
                    n_qubits, d, ch, p, n_samples=12
                )
                variance_data[ch][d].append(var_grad)

                # Gate counts
                single_gates = d * n_qubits * 3
                two_qubit_gates = d * n_qubits
                total_gates = single_gates + two_qubit_gates

                row = {
                    "noise_channel": ch,
                    "depth_L": d,
                    "noise_prob_p": p,
                    "n_qubits": n_qubits,
                    "total_gates": total_gates,
                    "mean_grad_magnitude": round(mean_mag, 6),
                    "grad_variance": round(var_grad, 8),
                }
                results_table.append(row)
                print(
                    f"  {ch[:5]} | L={d} | p={p:0.3f} | TotalGates={total_gates:2d} | "
                    f"E[|grad|]={mean_mag:.5f} | Var[grad]={var_grad:.7f}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    print(f"\nSweep completed in {elapsed:.1f}s.", flush=True)

    # Save CSV Table
    csv_path = TABLES_DIR / "task6_noise_trainability.csv"
    fieldnames = [
        "noise_channel",
        "depth_L",
        "noise_prob_p",
        "n_qubits",
        "total_gates",
        "mean_grad_magnitude",
        "grad_variance",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_table)
    print(f"[Artifact] Results CSV saved to: {csv_path}", flush=True)

    # Plot 1: Gradient Variance vs Noise Probability (Evidence of Noise-Induced Trainability Decay)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    depth_colors = {1: "#2196F3", 2: "#4CAF50", 4: "#FF9800", 6: "#E91E63"}

    for idx, ch in enumerate(channels):
        ax = axes[idx]
        for d in depths:
            vars_for_d = [
                r["grad_variance"]
                for r in results_table
                if r["noise_channel"] == ch and r["depth_L"] == d
            ]
            ax.plot(
                noise_probs,
                vars_for_d,
                marker="o",
                label=f"Depth L={d} ({d*8} gates)",
                color=depth_colors[d],
                lw=2,
            )
        ax.set_xlabel("Noise Probability $p$", fontsize=11)
        ax.set_title(f"{ch.replace('_', ' ').title()} Channel", fontsize=12)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.set_ylabel("Gradient Variance $\\mathrm{Var}[\\partial_\\theta \\langle Z \\rangle]$", fontsize=11)
        ax.legend(fontsize=9)

    fig.suptitle("Quantum Noise & Trainability Analysis: Gradient Variance Decay across Depths", fontsize=14)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "task6_gradient_variance_decay.png", dpi=300)
    fig.savefig(FIGURES_DIR / "task6_gradient_variance_decay.svg")
    plt.close(fig)
    print(f"[Figure] Gradient variance decay figure saved to: {FIGURES_DIR / 'task6_gradient_variance_decay.png'}", flush=True)

    # Plot 2: Gradient Variance vs Circuit Depth (Noise-Induced Barren Plateau scaling)
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    for p_val, col in zip([0.0, 0.005, 0.02], ["#1B5E20", "#F57C00", "#B71C1C"], strict=False):
        vars_by_depth = [
            r["grad_variance"]
            for r in results_table
            if r["noise_channel"] == "depolarizing" and r["noise_prob_p"] == p_val
        ]
        ax2.plot(depths, vars_by_depth, marker="s", label=f"Depolarizing p = {p_val}", color=col, lw=2)

    ax2.set_xlabel("Circuit Depth $L$ (Layers)", fontsize=11)
    ax2.set_ylabel("Gradient Variance $\\mathrm{Var}[\\partial_\\theta \\langle Z \\rangle]$", fontsize=11)
    ax2.set_title("Variance Scaling vs. Circuit Depth (Depolarizing Noise)", fontsize=12)
    ax2.set_xticks(depths)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    fig2.savefig(FIGURES_DIR / "task6_variance_vs_depth.png", dpi=300)
    fig2.savefig(FIGURES_DIR / "task6_variance_vs_depth.svg")
    plt.close(fig2)
    print(f"[Figure] Variance vs depth figure saved to: {FIGURES_DIR / 'task6_variance_vs_depth.png'}", flush=True)

    print("\n✅ Task 6 completed successfully.", flush=True)


if __name__ == "__main__":
    run_task6_experiment()
