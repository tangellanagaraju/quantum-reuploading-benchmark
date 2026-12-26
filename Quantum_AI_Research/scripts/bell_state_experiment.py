"""Day-1 Two-Qubit Bell-State Experiment (NumPy, Qiskit Aer, and PennyLane).

Constructs the Bell state |Phi+> = (|00> + |11>) / sqrt(2), verifies the exact
statevector and density matrix analytically with NumPy, samples finite-shot
measurements using Qiskit Aer and PennyLane, saves publication-quality circuit
and histogram figures, and logs verified outputs to JSON.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
LOGS_DIR = PROJECT_ROOT / "results" / "logs"
MPL_CACHE_DIR = LOGS_DIR / ".mplconfig"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pennylane as qml  # noqa: E402
from qiskit import QuantumCircuit  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SHOTS = 4096
SEED = 42
BASIS_STATES = ["00", "01", "10", "11"]


def numpy_bell_state() -> dict[str, object]:
    """Compute exact Bell statevector, density matrix, and probabilities via NumPy."""
    ket_0 = np.array([1.0, 0.0], dtype=np.complex128)
    ket_00 = np.kron(ket_0, ket_0)

    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    identity = np.eye(2, dtype=np.complex128)
    cnot = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0],
        ],
        dtype=np.complex128,
    )

    psi_after_h = np.kron(hadamard, identity) @ ket_00
    psi_bell = cnot @ psi_after_h
    probs = np.abs(psi_bell) ** 2
    rho = np.outer(psi_bell, psi_bell.conj())

    # Reduced density matrix of qubit 0: partial trace over qubit 1
    rho_tensor = rho.reshape(2, 2, 2, 2)
    rho_q0 = np.trace(rho_tensor, axis1=1, axis2=3)
    purity_full = float(np.real(np.trace(rho @ rho)))
    purity_q0 = float(np.real(np.trace(rho_q0 @ rho_q0)))

    return {
        "statevector_real": np.round(psi_bell.real, 8).tolist(),
        "probabilities": {s: float(np.round(p, 8)) for s, p in zip(BASIS_STATES, probs, strict=True)},
        "purity_full_system": round(purity_full, 8),
        "purity_reduced_q0": round(purity_q0, 8),
    }


def qiskit_bell_experiment(shots: int = SHOTS, seed: int = SEED) -> tuple[QuantumCircuit, dict[str, int]]:
    """Build and simulate the Bell-state circuit on Qiskit Aer."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])

    simulator = AerSimulator(seed_simulator=seed)
    job = simulator.run(qc, shots=shots, seed_simulator=seed)
    raw_counts = job.result().get_counts()
    counts = {state: int(raw_counts.get(state, 0)) for state in BASIS_STATES}
    return qc, counts


def pennylane_bell_experiment(shots: int = SHOTS, seed: int = SEED) -> dict[str, object]:
    """Run exact and finite-shot Bell-state simulations in PennyLane."""
    dev_exact = qml.device("default.qubit", wires=2)

    @qml.qnode(dev_exact)
    def exact_circuit():
        qml.Hadamard(wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.probs(wires=[0, 1])

    exact_probs = np.asarray(exact_circuit())

    dev_shots = qml.device("default.qubit", wires=2, seed=seed)

    @qml.set_shots(shots)
    @qml.qnode(dev_shots)
    def sampled_circuit():
        qml.Hadamard(wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.counts(wires=[0, 1])

    raw_counts = sampled_circuit()
    counts = {state: int(raw_counts.get(state, 0)) for state in BASIS_STATES}
    ascii_diagram = qml.draw(exact_circuit)()

    return {
        "exact_probs": {
            s: float(np.round(p, 8)) for s, p in zip(BASIS_STATES, exact_probs, strict=True)
        },
        "sampled_counts": counts,
        "circuit_ascii": ascii_diagram,
    }


def save_figures(
    qc: QuantumCircuit,
    theory_probs: dict[str, float],
    qiskit_counts: dict[str, int],
    pennylane_counts: dict[str, int],
    shots: int,
) -> dict[str, str]:
    """Save the Bell-state circuit diagram and comparative measurement histogram."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Circuit diagram via PennyLane draw_mpl (no pylatexenc dependency required)
    circuit_png = FIGURES_DIR / "bell_state_circuit.png"
    circuit_svg = FIGURES_DIR / "bell_state_circuit.svg"
    dev_draw = qml.device("default.qubit", wires=2)

    @qml.qnode(dev_draw)
    def bell_qnode():
        qml.Hadamard(wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.probs(wires=[0, 1])

    fig_circ, ax_circ = qml.draw_mpl(bell_qnode, style="pennylane")()
    ax_circ.set_title(r"Two-Qubit Bell State Circuit: $|\Phi^+\rangle = \mathrm{CNOT}(H \otimes I)|00\rangle$", fontsize=11, pad=12)
    fig_circ.savefig(circuit_png, dpi=300, bbox_inches="tight")
    fig_circ.savefig(circuit_svg, bbox_inches="tight")
    plt.close(fig_circ)

    # 2. Comparative probability histogram
    hist_png = FIGURES_DIR / "bell_state_histogram.png"
    hist_svg = FIGURES_DIR / "bell_state_histogram.svg"

    x = np.arange(len(BASIS_STATES))
    width = 0.25
    theory_vals = [theory_probs[s] for s in BASIS_STATES]
    qiskit_vals = [qiskit_counts[s] / shots for s in BASIS_STATES]
    pennylane_vals = [pennylane_counts[s] / shots for s in BASIS_STATES]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars_t = ax.bar(x - width, theory_vals, width, label="Exact Theory (NumPy)", color="#2B4C7E")
    bars_q = ax.bar(x, qiskit_vals, width, label=f"Qiskit Aer ({shots} shots)", color="#009E73")
    bars_p = ax.bar(x + width, pennylane_vals, width, label=f"PennyLane ({shots} shots)", color="#D55E00")

    ax.set_xticks(x)
    ax.set_xticklabels([f"|{s}⟩" for s in BASIS_STATES], fontsize=11)
    ax.set_ylabel("Measurement Probability", fontsize=11)
    ax.set_ylim(0.0, 0.65)
    ax.set_title(r"Bell State $|\Phi^+\rangle$ Measurement Distribution (Seed = 42)", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    for bars in (bars_t, bars_q, bars_p):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    fig.tight_layout()
    fig.savefig(hist_png, dpi=300, bbox_inches="tight")
    fig.savefig(hist_svg, bbox_inches="tight")
    plt.close(fig)

    return {
        "circuit_png": str(circuit_png),
        "circuit_svg": str(circuit_svg),
        "histogram_png": str(hist_png),
        "histogram_svg": str(hist_svg),
    }


def main() -> int:
    """Execute the Bell-state experiment and log verified results."""
    np_res = numpy_bell_state()
    qc, qiskit_counts = qiskit_bell_experiment(shots=SHOTS, seed=SEED)
    pl_res = pennylane_bell_experiment(shots=SHOTS, seed=SEED)

    figure_paths = save_figures(
        qc=qc,
        theory_probs=np_res["probabilities"],  # type: ignore[arg-type]
        qiskit_counts=qiskit_counts,
        pennylane_counts=pl_res["sampled_counts"],  # type: ignore[arg-type]
        shots=SHOTS,
    )

    payload = {
        "experiment": "day1_two_qubit_bell_state",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "shots": SHOTS,
        "seed": SEED,
        "numpy_exact": np_res,
        "qiskit_aer": {
            "counts": qiskit_counts,
            "probabilities": {s: round(qiskit_counts[s] / SHOTS, 6) for s in BASIS_STATES},
            "circuit_text": str(qc.draw(output="text")),
        },
        "pennylane": {
            "exact_probs": pl_res["exact_probs"],
            "counts": pl_res["sampled_counts"],
            "probabilities": {
                s: round(pl_res["sampled_counts"][s] / SHOTS, 6)  # type: ignore[index]
                for s in BASIS_STATES
            },
            "circuit_text": pl_res["circuit_ascii"],
        },
        "figures": figure_paths,
    }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "bell_state_experiment.json"
    log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== Two-Qubit Bell-State Experiment (|Phi+>) ===")
    print(f"NumPy statevector: {np_res['statevector_real']}")
    print(f"Full purity Tr(rho^2): {np_res['purity_full_system']}")
    print(f"Reduced qubit-0 purity Tr(rho_0^2): {np_res['purity_reduced_q0']} (maximally entangled!)")
    print(f"Qiskit Aer ({SHOTS} shots): {qiskit_counts}")
    print(f"PennyLane ({SHOTS} shots): {pl_res['sampled_counts']}")
    print(f"Saved log: {log_path}")
    for label, path in figure_paths.items():
        print(f"Saved {label}: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
