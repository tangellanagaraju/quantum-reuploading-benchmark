"""
src/statistical_analysis/bootstrap.py
=====================================
Bootstrap confidence interval estimation for paired experimental observations.
"""

from __future__ import annotations

import numpy as np


def paired_bootstrap_ci(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
    statistic: str = "mean",
    n_bootstraps: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """
    Computes non-parametric paired bootstrap confidence interval for difference (a - b).
    Preserves paired dependency structure by resampling difference vector.
    """
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if len(x) != len(y):
        raise ValueError("Inputs a and b must have equal paired length.")
        
    diff = x - y
    n = len(diff)
    if n == 0:
        return {"estimate": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "std_error": 0.0}
        
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_bootstraps, n))
    resampled_diffs = diff[indices]
    
    if statistic == "mean":
        stat_fn = np.mean
    elif statistic == "median":
        stat_fn = np.median
    else:
        raise ValueError(f"Unsupported statistic: {statistic}")
        
    point_est = float(stat_fn(diff))
    boot_stats = stat_fn(resampled_diffs, axis=1)
    
    alpha = (1.0 - confidence) / 2.0
    lower_pct = alpha * 100.0
    upper_pct = (1.0 - alpha) * 100.0
    
    ci_lower = float(np.percentile(boot_stats, lower_pct))
    ci_upper = float(np.percentile(boot_stats, upper_pct))
    std_error = float(np.std(boot_stats, ddof=1))
    
    return {
        "estimate": point_est,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "std_error": std_error,
        "n_bootstraps": n_bootstraps,
        "confidence": confidence,
    }
