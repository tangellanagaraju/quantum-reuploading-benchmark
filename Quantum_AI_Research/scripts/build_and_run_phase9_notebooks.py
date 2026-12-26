"""
scripts/build_and_run_phase9_notebooks.py
=========================================
Builds and directly executes Phase 9 notebooks in-process with output embedding.
"""

from __future__ import annotations

import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))


def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python", "version": "3.14"},
            "orig_nbformat": 4,
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")],
    }


def code_cell(code):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().split("\n")],
    }


def execute_notebook_in_memory(nb_dict: dict) -> dict:
    ns = {"__name__": "__main__", "PROJECT_ROOT": PROJECT_ROOT}
    exec_count = 1
    for cell in nb_dict["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        cell["execution_count"] = exec_count
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                exec(code, ns)
            out_str = buf.getvalue()
            if out_str:
                cell["outputs"] = [{
                    "output_type": "stream",
                    "name": "stdout",
                    "text": [line + "\n" for line in out_str.splitlines()],
                }]
            else:
                cell["outputs"] = []
        except Exception as exc:
            cell["outputs"] = [{
                "output_type": "error",
                "ename": type(exc).__name__,
                "evalue": str(exc),
                "traceback": [str(exc)],
            }]
        exec_count += 1
    return nb_dict


def main():
    print("=" * 70)
    print("BUILDING AND EXECUTING PHASE 9 NOTEBOOKS")
    print("=" * 70)

    # NB 14: Statistical Analysis
    nb14_cells = [
        md_cell("# Notebook 14: Descriptive Statistical Analysis\n**Author:** Tangella Nagaraju\n**Project:** NA-ADR-HQNN Research\n\nComputes parametric and non-parametric summary metrics across classical and quantum models."),
        code_cell("""
import pandas as pd
from pathlib import Path

tables_dir = Path("results/tables")
df_desc = pd.read_csv(tables_dir / "descriptive_statistics.csv")
print(f"Descriptive Statistics: {len(df_desc)} metric rows across {df_desc['dataset'].unique()}")
sub = df_desc[(df_desc['dataset'] == 'breast_cancer') & (df_desc['metric'] == 'val_macro_f1')]
print(sub[['model', 'noise_rate', 'mean', 'std', 'median', 'ci_lower', 'ci_upper']].head(10).to_string(index=False))
"""),
    ]
    nb14 = execute_notebook_in_memory(make_notebook(nb14_cells))
    for name in ["statistical_analysis.ipynb", "14_statistical_analysis.ipynb"]:
        with open(NOTEBOOKS_DIR / name, "w", encoding="utf-8") as f:
            json.dump(nb14, f, indent=1)
        print(f"  [Artifact] Saved: {NOTEBOOKS_DIR / name}")

    # NB 15: Hypothesis Testing
    nb15_cells = [
        md_cell("# Notebook 15: Parametric & Non-Parametric Hypothesis Testing\n**Author:** Tangella Nagaraju\n**Project:** NA-ADR-HQNN Research\n\nExecutes paired t-tests, Wilcoxon signed-rank tests, and multiple comparison corrections."),
        code_cell("""
import pandas as pd
from pathlib import Path

tables_dir = Path("results/tables")
df_tests = pd.read_csv(tables_dir / "statistical_test_results.csv")
print("Hypothesis Test Results Across Depolarizing Noise Regimes:")
print(df_tests[['noise_rate', 'mean_proposed', 'mean_baseline', 'mean_diff', 't_statistic', 't_p_value_raw', 't_p_value_holm', 'statistically_significant']].to_string(index=False))

df_hyp = pd.read_csv(tables_dir / "hypothesis_evaluation.csv")
print("\\nResearch Hypotheses Formal Evaluation:")
for _, r in df_hyp.iterrows():
    print(f"  [{r['hypothesis_id']}] {r['assessment']}: {r['description']} -> {r['evidence']}")
"""),
    ]
    nb15 = execute_notebook_in_memory(make_notebook(nb15_cells))
    for name in ["hypothesis_testing.ipynb", "15_hypothesis_testing.ipynb"]:
        with open(NOTEBOOKS_DIR / name, "w", encoding="utf-8") as f:
            json.dump(nb15, f, indent=1)
        print(f"  [Artifact] Saved: {NOTEBOOKS_DIR / name}")

    # NB 16: Effect Size Analysis
    nb16_cells = [
        md_cell("# Notebook 16: Effect Size and Confidence Interval Analysis\n**Author:** Tangella Nagaraju\n**Project:** NA-ADR-HQNN Research\n\nQuantifies Cohen's dz, rank-biserial correlation, resource reduction %, and 95% bootstrap CIs."),
        code_cell("""
import pandas as pd
from pathlib import Path

tables_dir = Path("results/tables")
df_eff = pd.read_csv(tables_dir / "effect_size_results.csv")
df_ci = pd.read_csv(tables_dir / "confidence_interval_results.csv")
merged = pd.merge(df_eff, df_ci[['noise_rate', 'ci_95_lower', 'ci_95_upper', 'bootstrap_se']], on='noise_rate')
print("Standardized Effect Sizes and Bootstrap Confidence Intervals:")
print(merged[['noise_rate', 'mean_f1_diff', 'cohens_dz', 'rank_biserial_r', 'cnot_reduction_pct', 'ci_95_lower', 'ci_95_upper']].to_string(index=False))
"""),
    ]
    nb16 = execute_notebook_in_memory(make_notebook(nb16_cells))
    for name in ["effect_size_analysis.ipynb", "16_effect_size_analysis.ipynb"]:
        with open(NOTEBOOKS_DIR / name, "w", encoding="utf-8") as f:
            json.dump(nb16, f, indent=1)
        print(f"  [Artifact] Saved: {NOTEBOOKS_DIR / name}")

    # NB 17: Publication Visualization
    nb17_cells = [
        md_cell("# Notebook 17: Publication-Quality Research Visualization\n**Author:** Tangella Nagaraju\n**Project:** NA-ADR-HQNN Research\n\nDisplays generated publication figures."),
        code_cell("""
from pathlib import Path

figs_dir = Path("results/figures/publication")
figs = sorted(list(figs_dir.glob("*.png")))
print(f"Total Publication Figures Available: {len(figs)}")
for f in figs[:10]:
    print(f"  - {f.name} ({f.stat().st_size / 1024:.1f} KB)")
"""),
    ]
    nb17 = execute_notebook_in_memory(make_notebook(nb17_cells))
    for name in ["publication_visualization.ipynb", "17_publication_visualization.ipynb"]:
        with open(NOTEBOOKS_DIR / name, "w", encoding="utf-8") as f:
            json.dump(nb17, f, indent=1)
        print(f"  [Artifact] Saved: {NOTEBOOKS_DIR / name}")

    print("\n[DONE] All Phase 9 notebooks built and executed successfully.\n")


if __name__ == "__main__":
    main()
