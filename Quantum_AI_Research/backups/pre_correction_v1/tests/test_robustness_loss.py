"""
tests/test_robustness_loss.py
=================================
Phase 7 — Robustness Loss Formula and Edge Case Tests
Author: Tangella Nagaraju

Tests the robustness penalty:
  R = max(0, accuracy_drop - tolerance_threshold)
where accuracy_drop = acc_noiseless - acc_noisy
"""

from __future__ import annotations

import numpy as np


def robustness_penalty(acc_noiseless: float, acc_noisy: float, tolerance: float = 0.0) -> float:
    """Compute robustness penalty: max(0, accuracy_drop - tolerance)."""
    return max(0.0, (acc_noiseless - acc_noisy) - tolerance)


def relative_robustness_degradation(acc_noiseless: float, acc_noisy: float) -> float:
    """Relative degradation: (acc_noiseless - acc_noisy) / acc_noiseless."""
    if acc_noiseless == 0.0:
        return 0.0
    return max(0.0, (acc_noiseless - acc_noisy) / acc_noiseless)


# ===========================================================================
# Basic Robustness Penalty
# ===========================================================================


def test_zero_penalty_when_no_degradation():
    """No accuracy drop → zero penalty."""
    assert robustness_penalty(0.9, 0.9) == 0.0


def test_zero_penalty_when_noisy_better():
    """If noisy accuracy > noiseless (numerical noise), penalty is clamped to 0."""
    assert robustness_penalty(0.9, 0.95) == 0.0


def test_positive_penalty_on_degradation():
    """Accuracy drop → positive penalty."""
    p = robustness_penalty(0.9, 0.8)
    assert abs(p - 0.1) < 1e-10


def test_penalty_with_tolerance():
    """Drop within tolerance → zero penalty; above → positive."""
    tol = 0.05
    # Drop 0.03 < tol: no penalty
    assert robustness_penalty(0.9, 0.87, tolerance=tol) == 0.0
    # Drop 0.08 > tol: penalty = 0.03
    p = robustness_penalty(0.9, 0.82, tolerance=tol)
    assert abs(p - 0.03) < 1e-10


def test_max_penalty_at_zero_noisy_accuracy():
    """Maximum penalty when noisy accuracy = 0."""
    p = robustness_penalty(0.9, 0.0)
    assert abs(p - 0.9) < 1e-10


def test_penalty_non_negative_always():
    """Penalty must always be non-negative."""
    for a1, a2 in [(0.5, 0.6), (1.0, 0.0), (0.0, 0.0), (0.5, 0.5)]:
        assert robustness_penalty(a1, a2) >= 0.0


# ===========================================================================
# Relative Degradation
# ===========================================================================


def test_relative_degradation_zero_when_no_drop():
    """No accuracy drop → 0% relative degradation."""
    assert relative_robustness_degradation(0.9, 0.9) == 0.0


def test_relative_degradation_fifty_percent():
    """50% drop in accuracy → 50% relative degradation."""
    rd = relative_robustness_degradation(0.8, 0.4)
    assert abs(rd - 0.5) < 1e-10


def test_relative_degradation_zero_base():
    """When noiseless accuracy = 0, degradation must be 0 (avoid division by zero)."""
    assert relative_robustness_degradation(0.0, 0.0) == 0.0


def test_relative_degradation_non_negative():
    """Relative degradation must always be non-negative."""
    for a1, a2 in [(0.9, 1.0), (0.9, 0.5), (0.0, 0.0), (0.5, 0.5)]:
        assert relative_robustness_degradation(a1, a2) >= 0.0


# ===========================================================================
# Noise Scenario Robustness
# ===========================================================================


def test_scenario_a_noiseless_vs_b_noisy():
    """Scenario A (noiseless train+infer) vs B (noisy infer): B should degrade."""
    acc_A = 0.92  # noiseless baseline
    acc_B = 0.87  # noisy inference degrades accuracy
    penalty = robustness_penalty(acc_A, acc_B, tolerance=0.02)
    assert penalty > 0.0, "Noisy inference should incur positive robustness penalty"


def test_scenario_c_noise_aware_training():
    """Noise-aware training (C) should have smaller penalty than unaware training (B)."""
    acc_A = 0.92  # noiseless
    acc_B_noisy = 0.85  # noisy inference without noise-aware training
    acc_C_noisy = 0.89  # noisy inference WITH noise-aware training
    pen_B = robustness_penalty(acc_A, acc_B_noisy)
    pen_C = robustness_penalty(acc_A, acc_C_noisy)
    assert pen_C <= pen_B, "Noise-aware training (C) should have smaller or equal robustness penalty than B"


def test_robustness_loss_formula_numpy():
    """Verify vectorized robustness loss computation over noise rates."""
    acc_noiseless = np.full(7, 0.92)
    acc_noisy = np.array([0.92, 0.91, 0.89, 0.86, 0.80, 0.70, 0.55])
    drops = acc_noiseless - acc_noisy
    penalties = np.maximum(0.0, drops)
    # Should be monotonically increasing
    assert np.all(np.diff(penalties) >= -1e-10), "Robustness penalty should not decrease with higher noise"
    # All non-negative
    assert np.all(penalties >= 0.0)
