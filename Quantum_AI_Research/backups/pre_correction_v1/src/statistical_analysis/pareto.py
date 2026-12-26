"""
src/statistical_analysis/pareto.py
==================================
Multi-objective Pareto optimality and non-dominated frontier analysis.
"""

from __future__ import annotations

import numpy as np


def is_pareto_efficient(costs: np.ndarray, maximize_mask: list[bool] | np.ndarray | None = None) -> np.ndarray:
    """
    Finds Pareto-efficient points in multi-objective space.
    costs: shape (N, D) where row i represents objectives for configuration i.
    maximize_mask: boolean list of length D where True means maximize, False means minimize.
                   If None, assumes all objectives are to be minimized.
    Returns: boolean mask of length N where True indicates non-dominated.
    """
    pts = np.asarray(costs, dtype=float).copy()
    n_pts, n_obj = pts.shape
    
    if maximize_mask is not None:
        for j, max_flag in enumerate(maximize_mask):
            if max_flag:
                pts[:, j] = -pts[:, j]  # Convert maximization to minimization
                
    is_efficient = np.ones(n_pts, dtype=bool)
    for i, c in enumerate(pts):
        if is_efficient[i]:
            # Keep any point that has at least one objective strictly better than c,
            # or is not dominated by c
            # Point i is dominated by point j if j <= i for all objectives and j < i for at least one
            dominates_i = np.all(pts <= c, axis=1) & np.any(pts < c, axis=1)
            if np.any(dominates_i):
                is_efficient[i] = False
                
    return is_efficient


def find_pareto_frontier(
    data: list[dict],
    objective_keys: list[str],
    maximize_mask: list[bool]
) -> list[dict]:
    """Extracts non-dominated records from a list of experimental dictionaries."""
    matrix = np.array([[row[k] for k in objective_keys] for row in data], dtype=float)
    efficient_mask = is_pareto_efficient(matrix, maximize_mask=maximize_mask)
    return [row for i, row in enumerate(data) if efficient_mask[i]]
