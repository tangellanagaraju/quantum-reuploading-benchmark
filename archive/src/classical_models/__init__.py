"""src/classical_models package."""

from src.classical_models.gradient_boosting import (
    count_gradient_boosting_nodes,
    train_gradient_boosting,
)
from src.classical_models.logistic_regression import (
    count_logistic_regression_params,
    train_logistic_regression,
)
from src.classical_models.mlp import (
    build_classical_mlp,
    count_parameters,
    predict_mlp,
    train_mlp,
)
from src.classical_models.pytorch_dnn import (
    PyTorchClassifier,
    predict_pytorch_dnn,
    train_pytorch_dnn,
)
from src.classical_models.random_forest import (
    count_random_forest_nodes,
    train_random_forest,
)
from src.classical_models.rff_baseline import (
    RFFBaseline,
    count_rff_params,
    train_rff,
)
from src.classical_models.svm_baseline import (
    count_svm_params,
    train_svm,
    tune_svm,
)

__all__ = [
    "PyTorchClassifier",
    "RFFBaseline",
    "build_classical_mlp",
    "count_gradient_boosting_nodes",
    "count_logistic_regression_params",
    "count_parameters",
    "count_random_forest_nodes",
    "count_rff_params",
    "count_svm_params",
    "predict_mlp",
    "predict_pytorch_dnn",
    "train_gradient_boosting",
    "train_logistic_regression",
    "train_mlp",
    "train_pytorch_dnn",
    "train_random_forest",
    "train_rff",
    "train_svm",
    "tune_svm",
]
