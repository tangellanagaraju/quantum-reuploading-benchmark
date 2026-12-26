"""
src/statistical_analysis/__init__.py
====================================
Comprehensive statistical analysis package for NA-ADR-HQNN benchmarking.
"""

from src.statistical_analysis.bootstrap import paired_bootstrap_ci
from src.statistical_analysis.descriptive import compute_descriptive_stats
from src.statistical_analysis.effect_sizes import (
    cohens_dz,
    rank_biserial_correlation,
    relative_reduction_pct,
)
from src.statistical_analysis.hypothesis_testing import (
    friedman_test_models,
    paired_t_test,
    permutation_test_paired,
    wilcoxon_test,
)
from src.statistical_analysis.multiple_testing import adjust_p_values
from src.statistical_analysis.pareto import find_pareto_frontier, is_pareto_efficient

__all__ = [
    "compute_descriptive_stats",
    "paired_t_test",
    "wilcoxon_test",
    "permutation_test_paired",
    "friedman_test_models",
    "adjust_p_values",
    "cohens_dz",
    "rank_biserial_correlation",
    "relative_reduction_pct",
    "paired_bootstrap_ci",
    "find_pareto_frontier",
    "is_pareto_efficient",
]
