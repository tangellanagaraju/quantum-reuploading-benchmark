"""
tests/test_confidence_intervals.py
==================================
Unit tests for paired bootstrap confidence interval calculations.
"""

import pytest
from src.statistical_analysis import paired_bootstrap_ci


def test_paired_bootstrap_ci_mean():
    a = [0.90, 0.92, 0.89, 0.91, 0.93]
    b = [0.80, 0.82, 0.81, 0.83, 0.80]
    res = paired_bootstrap_ci(a, b, statistic="mean", n_bootstraps=500, confidence=0.95, seed=42)
    assert res["estimate"] > 0
    assert res["ci_lower"] < res["estimate"] < res["ci_upper"]
    assert res["std_error"] > 0
    assert res["n_bootstraps"] == 500


def test_paired_bootstrap_ci_median():
    a = [10.0, 20.0, 30.0, 40.0, 50.0]
    b = [5.0, 15.0, 25.0, 35.0, 45.0]
    res = paired_bootstrap_ci(a, b, statistic="median", n_bootstraps=500, confidence=0.95, seed=42)
    assert pytest.approx(res["estimate"]) == 5.0
    assert res["ci_lower"] <= res["estimate"] <= res["ci_upper"]
