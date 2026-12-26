"""
tests/test_statistical_analysis.py
==================================
Unit tests for descriptive statistics, hypothesis tests, and multiple comparison corrections.
"""

import numpy as np
import pytest
from src.statistical_analysis import (
    adjust_p_values,
    compute_descriptive_stats,
    paired_t_test,
    permutation_test_paired,
    wilcoxon_test,
)


def test_compute_descriptive_stats():
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    res = compute_descriptive_stats(data)
    assert res["n"] == 5
    assert pytest.approx(res["mean"]) == 3.0
    assert pytest.approx(res["median"]) == 3.0
    assert pytest.approx(res["std"]) == np.std(data, ddof=1)
    assert res["min"] == 1.0
    assert res["max"] == 5.0
    assert res["ci_lower"] < res["mean"] < res["ci_upper"]


def test_descriptive_stats_empty_and_nan():
    empty_res = compute_descriptive_stats([])
    assert empty_res["n"] == 0
    assert np.isnan(empty_res["mean"])
    
    with_nan = [1.0, np.nan, 3.0]
    res = compute_descriptive_stats(with_nan)
    assert res["n"] == 2
    assert pytest.approx(res["mean"]) == 2.0


def test_paired_t_test():
    a = [0.85, 0.88, 0.90, 0.87, 0.89]
    b = [0.80, 0.82, 0.81, 0.83, 0.80]
    res = paired_t_test(a, b)
    assert res["n"] == 5
    assert res["mean_diff"] > 0
    assert res["statistic"] > 0
    assert res["p_value"] < 0.05


def test_wilcoxon_test():
    a = [0.85, 0.88, 0.90, 0.87, 0.89]
    b = [0.80, 0.82, 0.81, 0.83, 0.80]
    res = wilcoxon_test(a, b)
    assert res["n"] == 5
    assert res["median_diff"] > 0
    assert res["p_value"] <= 0.10


def test_permutation_test_paired():
    a = [10.0, 12.0, 14.0, 15.0, 11.0, 13.0]
    b = [2.0, 3.0, 1.0, 2.0, 1.5, 2.5]
    res = permutation_test_paired(a, b, n_permutations=1000, seed=42)
    assert res["observed_mean_diff"] > 0
    assert res["p_value"] < 0.10


def test_adjust_p_values():
    raw_p = [0.01, 0.04, 0.03, 0.20]
    
    # Bonferroni
    bonf = adjust_p_values(raw_p, method="bonferroni")
    assert pytest.approx(bonf[0]) == 0.04
    assert bonf[3] <= 1.0
    
    # Holm
    holm = adjust_p_values(raw_p, method="holm")
    assert holm[0] <= bonf[0]
    assert all(h <= 1.0 for h in holm)
    
    # FDR
    fdr = adjust_p_values(raw_p, method="fdr_bh")
    assert all(f <= 1.0 for f in fdr)
