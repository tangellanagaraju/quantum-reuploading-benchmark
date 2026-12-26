"""
scripts/run_phase6_notebooks.py
===============================
Direct execution engine for Phase 6 notebooks with output embedding.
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

PHASE6_NOTEBOOKS = [
    "adaptive_quantum_architecture",
    "resource_aware_optimization",
    "adaptive_model_analysis",
]


def execute_notebook(nb_stem: str) -> bool:
    nb_path = PROJECT / "notebooks" / f"{nb_stem}.ipynb"
    print(f"\n{'='*70}\nExecuting Phase 6 Notebook: {nb_stem}.ipynb\n{'='*70}")

    if not nb_path.exists():
        print(f"Error: Notebook {nb_path} does not exist.")
        return False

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

            outputs = []
            if out_txt:
                outputs.append({
                    "name": "stdout",
                    "output_type": "stream",
                    "text": [line + "\n" for line in out_txt.splitlines()],
                })
            cell["outputs"] = outputs
            exec_count += 1
            print(f"  [Cell {exec_count-1}] Executed successfully.")

        except Exception as e:
            all_ok = False
            tb = traceback.format_exc()
            print(f"  [Cell {exec_count}] FAILED: {e}")
            print(tb)
            cell["execution_count"] = exec_count
            cell["outputs"] = [{
                "ename": type(e).__name__,
                "evalue": str(e),
                "output_type": "error",
                "traceback": tb.splitlines(),
            }]
            break

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    status = "SUCCESS" if all_ok else "FAILED"
    print(f"Notebook {nb_stem}.ipynb execution {status} ({exec_count-1} cells executed).")
    return all_ok


def main():
    print("=" * 80)
    print("PHASE 6: IN-PROCESS JUPYTER NOTEBOOK EXECUTION")
    print("=" * 80)

    results = {}
    for nb in PHASE6_NOTEBOOKS:
        ok = execute_notebook(nb)
        results[nb] = ok

    print("\n" + "=" * 80)
    print("EXECUTION SUMMARY:")
    for nb, ok in results.items():
        print(f"  {nb}.ipynb: {'PASSED' if ok else 'FAILED'}")
    print("=" * 80)

    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
