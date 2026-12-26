"""Verify the Python, ML, and Quantum Computing research environment.

Checks required package imports, executes lightweight CPU smoke tests across
PyTorch, PennyLane (default.qubit & lightning.qubit), and Qiskit Aer, and writes
a reproducible environment snapshot to results/logs/environment_snapshot.json.
"""

from __future__ import annotations

import importlib
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_PATH = PROJECT_ROOT / "results" / "logs" / "environment_snapshot.json"
MPL_CACHE_DIR = PROJECT_ROOT / "results" / "logs" / ".mplconfig"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

REQUIRED_MODULES: list[tuple[str, str]] = [
    ("numpy", "NumPy"),
    ("scipy", "SciPy"),
    ("pandas", "Pandas"),
    ("matplotlib", "Matplotlib"),
    ("seaborn", "Seaborn"),
    ("sklearn", "Scikit-Learn"),
    ("torch", "PyTorch"),
    ("optuna", "Optuna"),
    ("pennylane", "PennyLane"),
    ("pennylane_lightning", "PennyLane Lightning"),
    ("qiskit", "Qiskit"),
    ("qiskit_aer", "Qiskit Aer"),
    ("statsmodels", "Statsmodels"),
    ("jupyterlab", "JupyterLab"),
    ("ipykernel", "IPykernel"),
    ("pytest", "Pytest"),
    ("yaml", "PyYAML"),
    ("tqdm", "tqdm"),
]

OPTIONAL_MODULES: list[tuple[str, str]] = [
    ("xgboost", "XGBoost"),
    ("mlflow", "MLflow"),
    ("qiskit_ibm_runtime", "Qiskit IBM Runtime"),
]


def check_packages() -> tuple[dict[str, str], dict[str, str]]:
    """Import required and optional packages and collect exact versions."""
    versions: dict[str, str] = {}
    missing_required: dict[str, str] = {}

    for module_name, label in REQUIRED_MODULES:
        try:
            mod = importlib.import_module(module_name)
            versions[label] = getattr(mod, "__version__", "installed")
        except Exception as exc:  # pragma: no cover - defensive diagnostics
            missing_required[label] = f"{type(exc).__name__}: {exc}"

    for module_name, label in OPTIONAL_MODULES:
        try:
            mod = importlib.import_module(module_name)
            versions[f"{label} (optional)"] = getattr(mod, "__version__", "installed")
        except Exception:
            versions[f"{label} (optional)"] = "not installed (deferred)"

    return versions, missing_required


def run_smoke_tests() -> dict[str, str]:
    """Run minimal functional tests for PyTorch, PennyLane, and Qiskit Aer."""
    import numpy as np
    import pennylane as qml
    import torch
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    results: dict[str, str] = {}

    # 1. PyTorch CPU tensor + autograd check
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    y = (x**2).sum()
    y.backward()
    assert torch.allclose(x.grad, torch.tensor([2.0, 4.0]))
    results["pytorch_cpu_autograd"] = f"PASS (cuda_available={torch.cuda.is_available()})"

    # 2. PennyLane default.qubit & lightning.qubit Bell state check
    for dev_name in ("default.qubit", "lightning.qubit"):
        dev = qml.device(dev_name, wires=2)

        @qml.qnode(dev)
        def bell_probs():
            qml.Hadamard(wires=0)
            qml.CNOT(wires=[0, 1])
            return qml.probs(wires=[0, 1])

        probs = np.asarray(bell_probs())
        assert np.allclose(probs, [0.5, 0.0, 0.0, 0.5], atol=1e-6)
        results[f"pennylane_{dev_name}"] = f"PASS (probs={np.round(probs, 4).tolist()})"

    # 3. Qiskit Aer Bell state check
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    sim = AerSimulator(seed_simulator=42)
    counts = sim.run(qc, shots=1024, seed_simulator=42).result().get_counts()
    assert set(counts.keys()).issubset({"00", "11"})
    results["qiskit_aer_bell"] = f"PASS (counts={counts})"

    return results


def main() -> int:
    """Execute full environment verification and persist snapshot JSON."""
    versions, missing = check_packages()
    smoke_results = run_smoke_tests() if not missing else {}

    import psutil

    mem = psutil.virtual_memory()
    snapshot = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_bytes": mem.total,
        "packages": versions,
        "missing_required": missing,
        "smoke_tests": smoke_results,
    }

    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    print("=== Environment Verification Report ===")
    print(f"Python: {platform.python_version()} ({sys.executable})")
    print(f"OS: {platform.platform()}")
    print("\nInstalled Packages:")
    for pkg, ver in versions.items():
        print(f"  - {pkg}: {ver}")

    if missing:
        print("\nMISSING REQUIRED PACKAGES:")
        for pkg, err in missing.items():
            print(f"  - {pkg}: {err}")
        return 1

    print("\nSmoke Tests:")
    for name, status in smoke_results.items():
        print(f"  - {name}: {status}")

    print(f"\nSnapshot saved to: {SNAPSHOT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
