"""Quantum noise models module — extended Phase 7 library."""

from src.noise_models.noise_channels import (
    # Constants
    SUPPORTED_CHANNELS,
    # Classes
    ReadoutErrorModel,
    amplitude_damping_kraus,
    apply_amplitude_damping,
    apply_bit_flip,
    apply_coherent_rotation_error,
    apply_combined_noise,
    apply_depolarizing,
    # Channel functions
    apply_noise_channel,
    apply_phase_damping,
    apply_phase_flip,
    apply_thermal_relaxation,
    bit_flip_kraus,
    coherent_rotation_kraus,
    combined_noise_kraus,
    # QNode factory
    create_noisy_qnode,
    # Kraus operators
    depolarizing_kraus,
    get_kraus_operators,
    phase_damping_kraus,
    phase_flip_kraus,
    thermal_relaxation_kraus,
    verify_density_matrix,
    # Verification
    verify_trace_preservation,
    verify_zero_noise_equivalence,
)

__all__ = [
    "apply_noise_channel",
    "apply_depolarizing",
    "apply_amplitude_damping",
    "apply_phase_damping",
    "apply_bit_flip",
    "apply_phase_flip",
    "apply_combined_noise",
    "apply_thermal_relaxation",
    "apply_coherent_rotation_error",
    "depolarizing_kraus",
    "amplitude_damping_kraus",
    "phase_damping_kraus",
    "bit_flip_kraus",
    "phase_flip_kraus",
    "combined_noise_kraus",
    "thermal_relaxation_kraus",
    "coherent_rotation_kraus",
    "get_kraus_operators",
    "verify_trace_preservation",
    "verify_density_matrix",
    "verify_zero_noise_equivalence",
    "create_noisy_qnode",
    "ReadoutErrorModel",
    "SUPPORTED_CHANNELS",
]
