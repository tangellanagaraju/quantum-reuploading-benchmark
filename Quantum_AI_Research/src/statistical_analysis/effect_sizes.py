"""
src/statistical_analysis/effect_sizes.py
========================================
Effect size measures for paired quantum machine learning benchmarks.
"""

from __future__ import annotations

import numpy as np


def cohens_dz(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    """Computes Cohen's dz for paired observations: mean(diff) / std(diff)."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    diff = x - y
    std_diff = np.std(diff, ddof=1)
    if std_diff == 0.0:
        return 0.0
    return float(np.mean(diff) / std_diff)


def rank_biserial_correlation(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    """Computes matched-pairs rank-biserial correlation r = (W+ - W-) / (W+ + W-)."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    diff = x - y
    diff = diff[diff != 0]
    if len(diff) == 0:
        return 0.0
        
    ranks = np.argsort(np.abs(diff)).argsort() + 1
    w_plus = np.sum(ranks[diff > 0])
    w_minus = np.sum(ranks[diff < 0])
    total = w_plus + w_minus
    if total == 0:
        return 0.0
    return float((w_plus - w_minus) / total)


def relative_reduction_pct(baseline_val: float, proposed_val: float) -> float:
    """Calculates percentage resource reduction: (baseline - proposed) / baseline * 100."""
    if baseline_val == 0.0:
        return 0.0
    return float((baseline_val - proposed_val) / baseline_val * 100.0)
