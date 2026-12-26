"""Day-1 verification tests for environment setup and Bell-state mathematics."""

from __future__ import annotations

import numpy as np
from scripts.bell_state_experiment import (
    numpy_bell_state,
    pennylane_bell_experiment,
    qiskit_bell_experiment,
)


def test_numpy_bell_state_properties() -> None:
    """Verify exact Bell state probabilities and reduced-state entanglement purity."""
    res = numpy_bell_state()
    probs = res["probabilities"]
    assert np.isclose(probs["00"], 0.5, atol=1e-7)
    assert np.isclose(probs["01"], 0.0, atol=1e-7)
    assert np.isclose(probs["10"], 0.0, atol=1e-7)
    assert np.isclose(probs["11"], 0.5, atol=1e-7)
    assert np.isclose(res["purity_full_system"], 1.0, atol=1e-7)
    assert np.isclose(res["purity_reduced_q0"], 0.5, atol=1e-7)


def test_qiskit_and_pennylane_bell_distributions() -> None:
    """Verify Qiskit Aer and PennyLane sample only |00> and |11> near 50/50."""
    shots = 1024
    _, q_counts = qiskit_bell_experiment(shots=shots, seed=42)
    pl_res = pennylane_bell_experiment(shots=shots, seed=42)
    pl_counts = pl_res["sampled_counts"]

    assert sum(q_counts.values()) == shots
    assert q_counts["01"] == 0 and q_counts["10"] == 0
    assert 0.4 < q_counts["00"] / shots < 0.6

    assert sum(pl_counts.values()) == shots
    assert pl_counts["01"] == 0 and pl_counts["10"] == 0
    assert 0.4 < pl_counts["00"] / shots < 0.6
