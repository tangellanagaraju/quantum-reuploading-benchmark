"""
scripts/run_phase5_notebooks.py
===============================
Direct execution engine for Phase 5 notebooks with output embedding.
Executes code cells in process and writes outputs back to .ipynb files.
"""

from __future__ import annotations

import io
import json
import os
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "src"))
os.chdir(PROJECT)

PHASE5_NOTEBOOKS = [
    "quantum_kernel_methods",
    "variational_quantum_classifier",
    "hybrid_quantum_neural_network",
    "data_reuploading_classifier",
    "quantum_noise_benchmarking",
]


def execute_notebook(nb_stem: str) -> bool:
    nb_path = PROJECT / "notebooks" / f"{nb_stem}.ipynb"
    print(f"\n{'='*70}\nExecuting Phase 5 Notebook: {nb_stem}.ipynb\n{'='*70}")

    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)

    ns: dict = {
        "__name__": "__main__",
        "__file__": str(nb_path),
    }

    exec_count = 1
    all_ok = True

    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue

        src = "".join(cell.get("source", []))
        if not src.strip():
            continue

        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                exec(compile(src, f"{nb_stem}-cell-{exec_count}", "exec"), ns)
            out_txt = buf.getvalue()
            cell["execution_count"] = exec_count
            cell["outputs"] = [
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": out_txt.splitlines(keepends=True),
                }
            ] if out_txt else []
            print(f"  [Cell {exec_count}] OK")
        except Exception:
            err = traceback.format_exc()
            cell["execution_count"] = exec_count
            cell["outputs"] = [
                {
                    "output_type": "error",
                    "ename": "Exception",
                    "evalue": str(sys.exc_info()[1]),
                    "traceback": err.splitlines(keepends=True),
                }
            ]
            print(f"  [Cell {exec_count}] FAILED:\n{err}")
            all_ok = False
            break
        exec_count += 1

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    return all_ok


def main():
    print("=" * 70)
    print("Executing all Phase 5 Research Notebooks")
    print("=" * 70)
    results = {}
    for nb in PHASE5_NOTEBOOKS:
        success = execute_notebook(nb)
        results[nb] = success

    print("\n" + "=" * 70)
    print("Phase 5 Notebook Execution Summary:")
    print("=" * 70)
    for nb, s in results.items():
        print(f"  {nb}.ipynb: {'PASSED' if s else 'FAILED'}")


if __name__ == "__main__":
    main()
