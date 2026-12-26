"""Quantum models module."""

from src.quantum_models.data_reuploading import (
    build_drq_device,
    drq_circuit,
    predict_drq,
    train_drq,
)
from src.quantum_models.feature_maps import (
    amplitude_embedding_circuit,
    angle_embedding_circuit,
    basis_embedding_circuit,
    data_reuploading_block,
    get_feature_map_resource_profile,
    phase_embedding_circuit,
    z_feature_map_circuit,
    zz_feature_map_circuit,
)
from src.quantum_models.qnn import (
    ConfigurableQNN,
    compute_gradient_statistics,
    create_qnn_qnode,
    get_qnn_resource_profile,
)
from src.quantum_models.quantum_kernel import (
    QuantumKernelClassifier,
    build_kernel_circuit,
    compute_quantum_kernel_matrix,
    verify_kernel_properties,
)
from src.quantum_models.vqc import (
    VariationalQuantumClassifier,
    create_vqc_qnode,
    get_vqc_resource_profile,
)
from src.quantum_models.vqc_basic import (
    build_vqc_device,
    predict_vqc,
    train_vqc,
    vqc_circuit,
)

__all__ = [
    "angle_embedding_circuit",
    "basis_embedding_circuit",
    "amplitude_embedding_circuit",
    "phase_embedding_circuit",
    "z_feature_map_circuit",
    "zz_feature_map_circuit",
    "data_reuploading_block",
    "get_feature_map_resource_profile",
    "QuantumKernelClassifier",
    "build_kernel_circuit",
    "compute_quantum_kernel_matrix",
    "verify_kernel_properties",
    "VariationalQuantumClassifier",
    "create_vqc_qnode",
    "get_vqc_resource_profile",
    "ConfigurableQNN",
    "compute_gradient_statistics",
    "create_qnn_qnode",
    "get_qnn_resource_profile",
    "build_drq_device",
    "drq_circuit",
    "predict_drq",
    "train_drq",
    "build_vqc_device",
    "predict_vqc",
    "train_vqc",
    "vqc_circuit",
]
