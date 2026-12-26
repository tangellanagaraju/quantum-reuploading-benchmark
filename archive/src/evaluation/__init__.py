"""src/evaluation package."""

from src.evaluation.metrics import (
    benchmark_model_execution,
    evaluate_classification_predictions,
)

__all__ = [
    "benchmark_model_execution",
    "evaluate_classification_predictions",
]
