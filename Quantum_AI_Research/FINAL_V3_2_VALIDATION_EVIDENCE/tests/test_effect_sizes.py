"""
tests/test_effect_sizes.py
==========================
Unit tests for standardized effect size calculations.
"""

import pytest
from src.statistical_analysis import (
    cohens_dz,
    rank_biserial_correlation,
    relative_reduction_pct,
)


def test_cohens_dz():
    a = [10.0, 11.0, 12.0, 13.0]
    b = [8.0, 9.0, 10.0, 11.0]
    dz = cohens_dz(a, b)
    # diff is constant [2, 2, 2, 2], std is 0 -> should return 0.0 safely
    assert dz == 0.0

    a_var = [10.0, 12.0, 11.0, 14.0]
    b_var = [8.0, 9.0, 10.0, 11.0]
    dz_var = cohens_dz(a_var, b_var)
    assert dz_var > 0.0


def test_rank_biserial():
    a = [10.0, 12.0, 14.0, 15.0]
    b = [5.0, 6.0, 7.0, 8.0]
    r = rank_biserial_correlation(a, b)
    assert pytest.approx(r) == 1.0

    r_equal = rank_biserial_correlation([5.0, 5.0], [5.0, 5.0])
    assert r_equal == 0.0


def test_relative_reduction():
    assert pytest.approx(relative_reduction_pct(12.0, 6.0)) == 50.0
    assert pytest.approx(relative_reduction_pct(12.0, 0.0)) == 100.0
    assert pytest.approx(relative_reduction_pct(0.0, 0.0)) == 0.0
