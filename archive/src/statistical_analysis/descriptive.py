"""
src/statistical_analysis/descriptive.py
=======================================
Descriptive statistical computation for empirical benchmark metrics.
"""

from __future__ import annotations

import numpy as np
import scipy.stats as stats


def compute_descriptive_stats(values: list[float] | np.ndarray, confidence: float = 0.95) -> dict[str, float]:
    """Computes sample size, mean, std, median, min, max, Q1, Q3, IQR, SEM, and CI."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    
    if n == 0:
        return {
            "n": 0, "mean": np.nan, "std": np.nan, "median": np.nan,
            "min": np.nan, "max": np.nan, "q1": np.nan, "q3": np.nan,
            "iqr": np.nan, "sem": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
        }
        
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    median = float(np.median(arr))
    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    iqr = q3 - q1
    sem = std / np.sqrt(n) if n > 1 else 0.0
    
    if n > 1 and std > 0:
        h = sem * stats.t.ppf((1 + confidence) / 2.0, df=n - 1)
        ci_lower = mean - h
        ci_upper = mean + h
    else:
        ci_lower = mean
        ci_upper = mean
        
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "median": median,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "sem": sem,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }
