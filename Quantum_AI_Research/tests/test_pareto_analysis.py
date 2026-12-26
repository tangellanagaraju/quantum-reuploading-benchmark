"""
tests/test_pareto_analysis.py
=============================
Unit tests for multi-objective Pareto dominance and frontier extraction.
"""

import numpy as np
from src.statistical_analysis import find_pareto_frontier, is_pareto_efficient


def test_is_pareto_efficient_minimization():
    # 2 objectives, both to minimize (e.g., loss, gate count)
    costs = np.array([
        [1.0, 10.0],  # efficient
        [2.0, 5.0],   # efficient
        [3.0, 12.0],  # dominated by [1.0, 10.0]
    ])
    eff = is_pareto_efficient(costs)
    assert eff[0]
    assert eff[1]
    assert not eff[2]


def test_find_pareto_frontier_mixed():
    # Objective 1: F1 (maximize), Objective 2: CNOTs (minimize)
    records = [
        {"model": "A", "f1": 0.90, "cnots": 12},  # efficient
        {"model": "B", "f1": 0.88, "cnots": 6},   # efficient
        {"model": "C", "f1": 0.80, "cnots": 12},  # dominated by A
    ]
    frontier = find_pareto_frontier(
        records,
        objective_keys=["f1", "cnots"],
        maximize_mask=[True, False],
    )
    names = [r["model"] for r in frontier]
    assert "A" in names
    assert "B" in names
    assert "C" not in names
