"""
src/statistical_analysis/hypothesis_testing.py
==============================================
Hypothesis testing suite (paired t-test, Wilcoxon, Permutation, Friedman).
"""

from __future__ import annotations

import numpy as np
import scipy.stats as stats


def paired_t_test(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
    alternative: str = "two-sided"
) -> dict[str, float | str]:
    """Computes paired Student's t-test between condition a and b."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if len(x) != len(y):
        raise ValueError("Inputs a and b must have identical paired length.")
    diff = x - y
    n = len(diff)
    if n < 2 or np.all(diff == 0):
        return {"test": "paired_t_test", "n": n, "statistic": 0.0, "p_value": 1.0, "mean_diff": 0.0}
        
    res = stats.ttest_rel(x, y, alternative=alternative)
    return {
        "test": "paired_t_test",
        "n": n,
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff, ddof=1)),
    }


def wilcoxon_test(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
    alternative: str = "two-sided"
) -> dict[str, float | str]:
    """Computes Wilcoxon signed-rank non-parametric test between paired conditions."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if len(x) != len(y):
        raise ValueError("Inputs a and b must have identical paired length.")
    diff = x - y
    non_zero = diff[diff != 0]
    n = len(non_zero)
    if n < 1:
        return {"test": "wilcoxon_signed_rank", "n": len(diff), "statistic": 0.0, "p_value": 1.0, "median_diff": 0.0}
        
    res = stats.wilcoxon(x, y, alternative=alternative, zero_method="wilcox")
    return {
        "test": "wilcoxon_signed_rank",
        "n": len(diff),
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "median_diff": float(np.median(diff)),
    }


def permutation_test_paired(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
    n_permutations: int = 2000,
    seed: int = 42,
) -> dict[str, float | str]:
    """Exact/Monte-Carlo paired sign-flip permutation test."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    diff = x - y
    n = len(diff)
    observed_mean = np.mean(diff)
    
    rng = np.random.default_rng(seed)
    # Random sign flips: +1 or -1
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, n))
    perm_means = np.mean(signs * diff, axis=1)
    
    # Two-sided p-value
    p_val = np.mean(np.abs(perm_means) >= np.abs(observed_mean))
    return {
        "test": "paired_permutation_test",
        "n": n,
        "n_permutations": n_permutations,
        "observed_mean_diff": float(observed_mean),
        "p_value": float(p_val),
    }


def friedman_test_models(model_arrays: list[list[float] | np.ndarray]) -> dict[str, float]:
    """Friedman non-parametric test for repeated measures across multiple models."""
    if len(model_arrays) < 3:
        raise ValueError("Friedman test requires at least 3 models.")
    res = stats.friedmanchisquare(*model_arrays)
    return {
        "test": "friedman_test",
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
    }
