"""
scripts/run_phase7_notebooks.py
===============================
Direct execution engine for Phase 7 notebooks with output embedding.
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

PHASE7_NOTEBOOKS = [
    "advanced_quantum_noise",
    "noise_robustness_analysis",
    "pareto_optimization",
    "11_advanced_quantum_noise",
    "12_noise_robustness_analysis",
    "13_pareto_optimization",
]


def execute_notebook(nb_stem: str) -> bool:
    nb_path = PROJECT / "notebooks" / f"{nb_stem}.ipynb"
    print(f"\n{'='*70}\nExecuting Phase 7 Notebook: {nb_stem}.ipynb\n{'='*70}")

    if not nb_path.exists():
        print(f"Error: Notebook {nb_path} does not exist.")
        return False

    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)

    ns: dict = {
        "__name__": "__main__",
        "__file__": str(nb_path),
        "display": print,  # In headless mode, display falls back to print
    }

    exec_count = 1
    all_ok = True

    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue

        src_lines = cell.get("source", [])
        code = "".join(src_lines)
        cell["execution_count"] = exec_count

        stdout_buf = io.StringIO()
        try:
            with redirect_stdout(stdout_buf):
                exec(compile(code, f"<{nb_stem}_cell_{exec_count}>", "exec"), ns)
            out_text = stdout_buf.getvalue()
            cell["outputs"] = [
                {
                    "name": "stdout",
                    "output_type": "stream",
                    "text": [line + "\n" for line in out_text.rstrip().split("\n")] if out_text else [],
                }
            ]
            print(f"  [Cell {exec_count}] OK: {len(out_text.splitlines())} output lines")
        except Exception as e:
            tb = traceback.format_exc()
            cell["outputs"] = [
                {
                    "ename": type(e).__name__,
                    "evalue": str(e),
                    "output_type": "error",
                    "traceback": tb.splitlines(),
                }
            ]
            print(f"  [Cell {exec_count}] ERROR: {type(e).__name__}: {e}")
            all_ok = False

        exec_count += 1

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    print(f"[{'PASS' if all_ok else 'FAIL'}] Finished {nb_stem}.ipynb -> Embedded {exec_count-1} cells.")
    return all_ok


def main():
    print("=" * 70)
    print("PHASE 7 NOTEBOOK SUITE EXECUTION")
    print("=" * 70)

    results = {}
    for nb in PHASE7_NOTEBOOKS:
        results[nb] = execute_notebook(nb)

    print("\n" + "=" * 70)
    print("PHASE 7 NOTEBOOK EXECUTION SUMMARY")
    print("=" * 70)
    all_passed = True
    for nb, ok in results.items():
        status = "PASSED" if ok else "FAILED"
        if not ok:
            all_passed = False
        print(f"  {nb:<35} : {status}")

    print(f"\nFinal Result: {'ALL NOTEBOOKS PASSED' if all_passed else 'SOME NOTEBOOKS FAILED'}\n")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
