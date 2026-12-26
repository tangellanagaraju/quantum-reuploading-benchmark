"""
tests/test_protocol_v3_2.py
===========================
Unit & integrity tests for Protocol v3.2 components (Banknote loader, deduplication,
test-split lock, and fold-local Pipeline classical baseline tuning).
Runs strictly on train/val without unlocking held-out test splits.
"""

from __future__ import annotations

import numpy as np
from src.classical_models.v3_2_pipelines import run_v3_2_classical_suite
from src.datasets.banknote_v3_2 import load_deduplicated_banknote, prepare_banknote_v3_2_splits


def test_banknote_deduplication_and_sha256() -> None:
    X, y, meta = load_deduplicated_banknote(verify_sha256=True)
    assert meta["observed_raw_rows"] == 1372
    assert meta["observed_duplicates_removed"] == 24
    assert X.shape == (1348, 4)
    assert y.shape == (1348,)
    assert set(np.unique(y).tolist()) == {0, 1}


def test_banknote_split_lock_and_bounds() -> None:
    pack = prepare_banknote_v3_2_splits(seed=42, allow_test=False)
    assert pack["test_locked"] is True
    assert pack["raw_splits"]["test"] is None
    assert pack["quantum_angles"]["test"] is None
    assert pack["counts"] == {"total_deduplicated": 1348, "train": 808, "val": 270, "test": 270}

    X_tr_ang, _ = pack["quantum_angles"]["train"]
    X_va_ang, _ = pack["quantum_angles"]["val"]
    assert np.isclose(X_tr_ang.min(), 0.0, atol=1e-9)
    assert np.isclose(X_tr_ang.max(), np.pi, atol=1e-9)
    assert np.all(np.isfinite(X_va_ang))


def test_v3_2_classical_pipeline_suite_smoke() -> None:
    pack = prepare_banknote_v3_2_splits(seed=42, allow_test=False)
    X_tr, y_tr = pack["raw_splits"]["train"]
    X_va, y_va = pack["raw_splits"]["val"]
    res = run_v3_2_classical_suite(
        X_tr,
        y_tr,
        X_va,
        y_va,
        n_qubits=4,
        seed=42,
        n_trials=3,
        n_cv_folds=3,
        feature_mode="Reduced_Features",
    )
    models = [r["model"] for r in res]
    assert set(models) == {
        "DummyMajority",
        "LogisticRegression",
        "SVM_RBF",
        "Tuned_RFF",
        "RandomForest",
        "CompactMLP",
        "StandardMLP",
    }
    for row in res:
        assert 0.0 <= row["eval_macro_f1"] <= 1.0
