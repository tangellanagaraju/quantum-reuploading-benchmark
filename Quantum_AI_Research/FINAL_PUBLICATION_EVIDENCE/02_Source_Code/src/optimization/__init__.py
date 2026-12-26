"""src/optimization/__init__.py
============================
Optimization and Architecture Controller Modules.
"""

from src.optimization.controller import ArchitectureCandidate, NoiseAwareController
from src.optimization.resource_optimizer import (
    InfeasibleResourceBudgetException,
    ResourceBudget,
    compute_normalized_resources,
    compute_robustness_loss,
    evaluate_multi_objective_score,
    is_architecture_feasible,
)

__all__ = [
    "ArchitectureCandidate",
    "NoiseAwareController",
    "InfeasibleResourceBudgetException",
    "ResourceBudget",
    "compute_normalized_resources",
    "compute_robustness_loss",
    "evaluate_multi_objective_score",
    "is_architecture_feasible",
]
