"""Execute all notebook code cells as a direct Python script.
Captures stdout and embeds cell outputs directly into .ipynb files for JupyterLab.
Skips kernel timeout overhead. Generates all figures and verifies outputs.
Run from project root: .venv\\Scripts\\python.exe scripts\\run_notebooks_direct.py
"""
from __future__ import annotations

import io
import json
import os
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

# ── project root on PATH so src imports work ─────────────────────────────────
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "src"))
os.chdir(PROJECT)

# ── matplotlib must be Agg before any other import ───────────────────────────
os.environ["MPLCONFIGDIR"] = str(PROJECT / "results" / "logs" / ".mplconfig")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(PROJECT / "results" / "figures", exist_ok=True)
os.makedirs(PROJECT / "results" / "tables",  exist_ok=True)
os.makedirs(PROJECT / "results" / "raw",     exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

NOTEBOOKS = [
    "01_mathematical_foundations",
    "02_quantum_fundamentals",
    "03_quantum_gates",
    "04_quantum_entanglement",
    "05_quantum_noise_basics",
    "05_quantum_algorithms",
    "06_quantum_data_encoding",
    "07_quantum_machine_learning",
    "08_quantum_neural_networks",
    "09_quantum_noise",
    "10_adaptive_quantum_circuits",
    "dataset_analysis",
    "classical_benchmarking",
]

RESULTS: dict[str, dict] = {}


def run_notebook(nb_stem: str) -> dict:
    nb_path = PROJECT / "notebooks" / f"{nb_stem}.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    print(f"\n{'='*60}")
    print(f"Running: {nb_stem}.ipynb")
    print("="*60)

    # Shared namespace across all cells in this notebook
    ns: dict = {
        "__name__": "__notebook__",
        "__file__": str(nb_path),
        "PROJECT_ROOT": PROJECT,
    }

    passed = 0
    failed = 0
    errors: list[str] = []
    code_cell_counter = 0

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue

        code_cell_counter += 1
        src = cell["source"]
        if isinstance(src, list):
            src = "".join(src)

        if not src.strip():
            passed += 1
            continue

        src = src.replace("plt.show()", "plt.close('all')")

        stdout_buf = io.StringIO()
        cell["execution_count"] = code_cell_counter
        try:
            with redirect_stdout(stdout_buf):
                exec(compile(src, f"{nb_stem}_cell{idx}", "exec"), ns)
            passed += 1
            output_str = stdout_buf.getvalue()
            if output_str:
                cell["outputs"] = [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": [line + "\n" for line in output_str.splitlines()],
                    }
                ]
            else:
                cell["outputs"] = []
            print(f"  Cell {code_cell_counter:2d}: OK")
        except Exception as exc:
            failed += 1
            err_msg = f"Cell {code_cell_counter}: {type(exc).__name__}: {exc}"
            errors.append(err_msg)
            print(f"  Cell {code_cell_counter:2d}: FAILED — {type(exc).__name__}: {exc}")
            traceback.print_exc()

    # Save notebook with embedded outputs
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    result = {
        "notebook": nb_stem,
        "code_cells": code_cell_counter,
        "passed": passed,
        "failed": failed,
        "errors": errors,
    }
    RESULTS[nb_stem] = result
    status = "✅ ALL PASS" if failed == 0 else f"❌ {failed} FAILED"
    print(f"\nResult: {passed}/{code_cell_counter} cells passed  {status}")
    return result


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else NOTEBOOKS
    for nb_stem in targets:
        try:
            run_notebook(nb_stem)
        except Exception as exc:
            print(f"\n❌ Fatal error in {nb_stem}: {exc}")
            traceback.print_exc()
            RESULTS[nb_stem] = {"notebook": nb_stem, "fatal": str(exc)}

    print("\n" + "="*60)
    print("ALL NOTEBOOKS EXECUTION SUMMARY")
    print("="*60)
    total_pass = total_fail = 0
    for nb_stem, r in RESULTS.items():
        if "fatal" in r:
            print(f"  ❌ {nb_stem}: FATAL — {r['fatal']}")
        else:
            status = "✅" if r["failed"] == 0 else "❌"
            print(f"  {status} {nb_stem:<30}: {r['passed']}/{r['code_cells']} cells passed")
            total_pass += r["passed"]
            total_fail += r["failed"]

    print(f"\nTotal: {total_pass} passed, {total_fail} failed")

    # Save run summary
    summary_path = PROJECT / "results" / "raw" / "notebook_execution_summary.json"
    import json as _json
    summary_path.write_text(
        _json.dumps(RESULTS, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nSummary saved to: {summary_path}")

    return total_fail


if __name__ == "__main__":
    sys.exit(main())
