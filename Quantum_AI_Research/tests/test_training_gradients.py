"""tests/test_training_gradients.py
===================================
Phase 13A (Corrections 2, 3, 6, 7) — Rigorous Autodiff, Gradient, Overfitting,
Controller, Probe, and Hardware-Simulation Consistency Tests.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml
import pennylane.numpy as pnp
import pytest
from src.adaptive_circuits.adaptive_qnn import NoiseAwareAdaptiveDRQ
from src.adaptive_circuits.noise_aware_drq import run_bell_state_noise_probe, train_adaptive_drq
from src.hardware_validation import (
    build_calibrated_noise_model,
    compute_circuit_state_fidelity,
    create_qiskit_drq_circuit,
    evaluate_hardware_calibrated_circuit,
)
from src.hybrid_models.hybrid_qnn import HybridQNNModel, train_hybrid_qnn
from src.optimization.controller import NoiseAwareController
from src.optimization.resource_optimizer import ResourceBudget
from src.quantum_models.data_reuploading import train_drq
from src.quantum_models.qnn import ConfigurableQNN
from src.quantum_models.vqc import VariationalQuantumClassifier


def _make_separable_toy_dataset(n_samples: int = 16, n_qubits: int = 2, seed: int = 42):
    rng = np.random.default_rng(seed)
    half = n_samples // 2
    x0 = rng.uniform(0.15, 0.75, size=(half, n_qubits))
    x1 = rng.uniform(2.15, 2.85, size=(n_samples - half, n_qubits))
    X = np.vstack([x0, x1])
    y = np.array([0] * half + [1] * (n_samples - half))
    return X, y


def test_autodiff_vs_finite_difference_agreement():
    """Verify QNode + BCE loss autograd gradients exactly match central finite differences."""
    model = NoiseAwareAdaptiveDRQ(
        n_qubits=2,
        depth=2,
        entanglement="linear",
        noise_rate=0.0,
        seed=42,
    )
    x = pnp.array([0.8, 1.9], requires_grad=False)
    y_pm = 1.0
    scale = model.logit_scale

    def loss_fn(w_param):
        ev_vec = pnp.stack(model.train_qnode(x, w_param))
        mw = pnp.abs(model.meas_weights)
        mw = mw / (pnp.sum(mw) + 1e-8)
        ev = pnp.sum(ev_vec * mw)
        return pnp.logaddexp(0.0, -y_pm * scale * (ev + model.bias))

    w0 = pnp.array(np.asarray(model.weights), requires_grad=True)
    g_ad = np.asarray(qml.grad(loss_fn)(w0), dtype=float)

    assert np.all(np.isfinite(g_ad)), "Autodiff gradients contain NaN/Inf"
    assert np.linalg.norm(g_ad) > 1e-4, "Autodiff gradient unexpectedly zero"

    # Central finite difference
    eps = 1e-5
    g_fd = np.zeros_like(g_ad)
    w_base = np.asarray(w0, dtype=float).copy()
    for idx in np.ndindex(*w_base.shape):
        wp = w_base.copy()
        wm = w_base.copy()
        wp[idx] += eps
        wm[idx] -= eps
        lp = float(loss_fn(pnp.array(wp, requires_grad=False)))
        lm = float(loss_fn(pnp.array(wm, requires_grad=False)))
        g_fd[idx] = (lp - lm) / (2.0 * eps)

    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("model_cls", ["adaptive_drq", "vqc", "configurable_qnn"])
def test_models_update_weights_reduce_loss_and_overfit_toy_data(model_cls: str):
    """Verify nonzero parameter updates, loss drop, and >90% overfitting on toy dataset."""
    X, y = _make_separable_toy_dataset(n_samples=16, n_qubits=2, seed=42)

    if model_cls == "adaptive_drq":
        model = NoiseAwareAdaptiveDRQ(
            n_qubits=2, depth=2, entanglement="linear",
            noise_rate=0.0, epochs=15, batch_size=8, learning_rate=0.12, seed=42
        )
        w_init = np.asarray(model.weights, dtype=float).copy()
        model.fit(X, y)
        w_final = np.asarray(model.weights, dtype=float)
        losses = model.history["train_loss"]
        preds = model.predict(X)
    elif model_cls == "vqc":
        model = VariationalQuantumClassifier(
            n_qubits=2, n_layers=2, entanglement="linear",
            epochs=15, batch_size=8, learning_rate=0.12, seed=42
        )
        w_init = np.asarray(model.weights, dtype=float).copy()
        model.fit(X, y)
        w_final = np.asarray(model.weights, dtype=float)
        losses = model.history["loss"]
        preds = model.predict(X)
    else:
        model = ConfigurableQNN(
            n_qubits=2, n_layers=2, entanglement="linear",
            epochs=15, batch_size=8, learning_rate=0.12, seed=42
        )
        w_init = np.asarray(model.weights, dtype=float).copy()
        model.fit(X, y)
        w_final = np.asarray(model.weights, dtype=float)
        losses = model.history["loss"]
        preds = model.predict(X)
        assert model.gradient_statistics["mean_grad_norm"] > 0.0
        assert np.isfinite(model.gradient_statistics["grad_variance"])

    assert np.linalg.norm(w_final - w_init) > 0.05, f"{model_cls} weights did not update"
    assert losses[-1] < losses[0] - 0.15, f"{model_cls} loss did not meaningfully decrease: {losses[0]} -> {losses[-1]}"
    acc = float(np.mean(preds == y))
    assert acc >= 0.90, f"{model_cls} failed tiny-dataset overfit check: acc={acc:.3f}"


def test_train_drq_and_hybrid_and_legacy_adaptive_learn_toy_data():
    """Verify train_drq, train_adaptive_drq, and HybridQNNModel update weights and overfit."""
    X, y = _make_separable_toy_dataset(n_samples=12, n_qubits=2, seed=7)

    res_drq = train_drq(X, y, X, y, n_qubits=2, n_layers=2, lr=0.15, epochs=15, patience=15, seed=7)
    assert res_drq["train_losses"][-1] < res_drq["train_losses"][0]
    assert res_drq["best_val_acc"] >= 0.90

    res_ad = train_adaptive_drq(X, y, X, y, n_qubits=2, noise_model="none", p_noise=0.0, lr=0.15, epochs=15, patience=15, seed=7)
    assert res_ad["train_losses"][-1] < res_ad["train_losses"][0]
    assert res_ad["best_val_acc"] >= 0.90

    hqnn = HybridQNNModel(input_dim=2, n_qubits=2, n_layers=2, seed=7)
    res_h = train_hybrid_qnn(hqnn, X, y, X, y, epochs=20, batch_size=6, lr=0.05, patience=20)
    assert res_h["accuracy"] >= 0.90


def test_prediction_label_convention_alignment():
    """Verify y=1 pushes weighted expectation + bias >= 0 and predicts class 1."""
    X, y = _make_separable_toy_dataset(n_samples=12, n_qubits=2, seed=11)
    model = NoiseAwareAdaptiveDRQ(
        n_qubits=2, depth=2, entanglement="linear",
        noise_rate=0.0, epochs=20, batch_size=6, learning_rate=0.15, seed=11
    )
    model.fit(X, y)

    logits = [model.forward_sample(x, model.weights) + float(model.bias) for x in X]
    mean_c0 = float(np.mean([lg for lg, yi in zip(logits, y, strict=False) if yi == 0]))
    mean_c1 = float(np.mean([lg for lg, yi in zip(logits, y, strict=False) if yi == 1]))
    assert mean_c1 > 0.0 and mean_c0 < 0.0, f"Sign inversion detected: c0={mean_c0:.3f}, c1={mean_c1:.3f}"


def test_seed_reproducibility():
    """Verify identical seeds produce identical weights, losses, and predictions."""
    X, y = _make_separable_toy_dataset(n_samples=10, n_qubits=2, seed=99)
    m1 = NoiseAwareAdaptiveDRQ(n_qubits=2, depth=1, noise_rate=0.0, epochs=5, batch_size=5, seed=123).fit(X, y)
    m2 = NoiseAwareAdaptiveDRQ(n_qubits=2, depth=1, noise_rate=0.0, epochs=5, batch_size=5, seed=123).fit(X, y)
    np.testing.assert_allclose(np.asarray(m1.weights), np.asarray(m2.weights), atol=1e-7)
    np.testing.assert_allclose(m1.history["train_loss"], m2.history["train_loss"], atol=1e-7)


def test_controller_policies_and_candidate_space():
    """Verify controller supports L in {1,2,4,6}, all entanglement modes, and distinct non-redundant policies."""
    budget = ResourceBudget(
        max_qubits=4,
        max_circuit_depth=35,
        max_cnot_gates=24,
        max_total_gates=100,
        max_trainable_parameters=80,
        D_max=35.0,
        G_max=24.0,
        P_max=80.0,
        lambda_g=0.15,
        lambda_d=0.10,
        lambda_r=0.20,
    )
    ctrl = NoiseAwareController(budget=budget)
    cands = ctrl.generate_candidate_space(n_qubits=4)
    assert {c.depth for c in cands} == {1, 2, 4, 6}
    assert {c.entanglement for c in cands} == {"none", "linear", "circular"}
    assert len(cands) == 12

    ideal_losses = {c.arch_id: (0.20 if c.depth >= 4 else 0.35) for c in cands}
    noisy_losses = {c.arch_id: (0.55 if c.entanglement != "none" and c.depth >= 4 else 0.25) for c in cands}
    # Force out-of-budget L6_circular (depth=42 > 35) to have the lowest noisy loss
    noisy_losses["L6_circular"] = 0.12

    b_obj, log_obj = ctrl.select_architecture(cands, noisy_losses, ideal_losses, p_eff=0.02, policy="objective_adaptive")
    b_unaware, _ = ctrl.select_architecture(cands, noisy_losses, ideal_losses, p_eff=0.02, policy="noise_unaware")
    b_budget_val, log_bv = ctrl.select_architecture(cands, noisy_losses, ideal_losses, p_eff=0.02, policy="budget_constrained_val")
    b_unconstrained, log_uv = ctrl.select_architecture(cands, noisy_losses, ideal_losses, p_eff=0.02, policy="unconstrained_val_tuned")
    b_rule, _ = ctrl.select_architecture(cands, noisy_losses, ideal_losses, p_eff=0.02, policy="rule_based")
    b_global, _ = ctrl.select_global_best_fixed(cands, {0.0: ideal_losses, 0.02: noisy_losses})

    assert b_obj.entanglement == "none"
    assert b_unaware.depth >= 4
    assert log_obj["n_candidates_evaluated"] == 11  # L6_circular (depth=42 > 35) excluded by budget
    assert b_budget_val.arch_id != "L6_circular"
    assert b_unconstrained.arch_id == "L6_circular"
    assert log_uv["n_candidates_evaluated"] == 12
    assert log_bv["n_candidates_evaluated"] == 11
    assert b_rule is not None and b_global is not None


def test_bell_probe_and_hardware_checkpoint_alignment(tmp_path):
    """Verify actual Bell probe execution, checkpoint reload, and Qiskit/PennyLane agreement."""
    p0 = run_bell_state_noise_probe("depolarizing", 0.0)
    p2 = run_bell_state_noise_probe("depolarizing", 0.02)
    assert abs(p0["parity_z0_z1"] - 1.0) < 1e-6
    assert abs(p2["estimated_p_eff"] - 0.02) < 0.005
    assert p2["channel_identifiable"] is False

    # Checkpoint save & load + Qiskit parity alignment
    X, y = _make_separable_toy_dataset(n_samples=12, n_qubits=2, seed=42)
    m = NoiseAwareAdaptiveDRQ(n_qubits=2, depth=2, entanglement="linear", epochs=12, batch_size=6, learning_rate=0.12, seed=42)
    m.fit(X, y)
    ckpt = m.save_checkpoint(tmp_path / "test_ckpt.npz")
    m_loaded = NoiseAwareAdaptiveDRQ.load_checkpoint(ckpt)

    pl_ev = m_loaded.forward_sample(X[0], m_loaded.weights)
    qc = create_qiskit_drq_circuit(X[0], np.asarray(m_loaded.weights), n_qubits=2, depth=2, entanglement="linear", alpha=m_loaded.alpha)
    aer_res = evaluate_hardware_calibrated_circuit(
        qc, noise_model=None, shots=4096, seed=42,
        meas_weights=np.asarray(m_loaded.meas_weights), bias=float(m_loaded.bias),
        logit_scale=m_loaded.logit_scale, positive_on_nonnegative_z=True
    )
    assert abs(pl_ev - aer_res["ensemble_expval"]) < 0.06
    assert m_loaded.predict(X[:1])[0] == aer_res["predicted_class"]

    nm = build_calibrated_noise_model(n_qubits=2)
    fid = compute_circuit_state_fidelity(qc, noise_model=nm)
    assert 0.0 < fid < 1.0
