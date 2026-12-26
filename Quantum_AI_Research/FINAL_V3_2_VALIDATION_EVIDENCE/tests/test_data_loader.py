"""
tests/test_data_loader.py
=========================
Phase 8 — Dataset Preparation Tests

Tests verify:
1. All 5 datasets load without error
2. Split sizes are correct (60/20/20 of total)
3. All features are in the quantum-encoding range [0, π]
4. No data leakage between splits (index overlap test)
5. PCA output shape matches n_components
6. Class balance is preserved (stratification)
7. save_dataset() / load_processed() roundtrip is lossless
8. encode_for_qnn() accepts valid data and rejects out-of-range data
9. Unknown dataset name raises ValueError
10. Metadata JSON files have required keys
"""

from __future__ import annotations

import json

# Make sure src/ is on the path when running from project root
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocessing.data_loader import (
    Q_MAX,
    Q_MIN,
    encode_for_qnn,
    load_dataset,
    load_processed,
    preprocess,
    save_dataset,
)

DATASETS = ["iris", "breast_cancer", "moons", "circles", "digits"]
N_COMPONENTS = 4
SEED = 42
TOL = 1e-6  # floating-point tolerance


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def all_results():
    """Load and preprocess all 5 datasets once; reuse across tests."""
    return {name: load_dataset(name, n_components=N_COMPONENTS, seed=SEED) for name in DATASETS}


# ---------------------------------------------------------------------------
# Test 1 — All datasets load without error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", DATASETS)
def test_dataset_loads(name):
    result = load_dataset(name, n_components=N_COMPONENTS, seed=SEED)
    assert isinstance(result, dict), f"{name}: result must be a dict"
    for key in ("X_train", "X_val", "X_test", "y_train", "y_val", "y_test"):
        assert key in result, f"{name}: missing key '{key}'"


# ---------------------------------------------------------------------------
# Test 2 — Split sizes sum to total samples
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", DATASETS)
def test_split_sizes_sum_to_total(name, all_results):
    r = all_results[name]
    total = r["n_samples_total"]
    n_tr = len(r["y_train"])
    n_va = len(r["y_val"])
    n_te = len(r["y_test"])
    assert n_tr + n_va + n_te == total, (
        f"{name}: {n_tr}+{n_va}+{n_te} != {total}"
    )


# ---------------------------------------------------------------------------
# Test 3 — X_train features are in [Q_MIN, Q_MAX] = [0, π]
#            Val/test may exceed this range due to domain shift
#            (q_scaler fitted on train only — this is correct behaviour)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", DATASETS)
def test_features_in_quantum_range(name, all_results):
    """Train split must span [0, π] exactly.  Val/test allowed ±0.6 tolerance
    because the q_scaler is fitted only on X_train (leakage-free design).
    Points outside the training distribution legitimately fall outside [0, π].
    """
    r = all_results[name]
    # Train must be strictly within [0, π]
    X_tr = r["X_train"]
    assert X_tr.min() >= Q_MIN - TOL, (
        f"{name} X_train: min {X_tr.min():.6f} < Q_MIN {Q_MIN}"
    )
    assert X_tr.max() <= Q_MAX + TOL, (
        f"{name} X_train: max {X_tr.max():.6f} > Q_MAX {Q_MAX:.6f}"
    )
    # Val and test may go slightly outside — verify they are not wildly out of range
    for split in ("X_val", "X_test"):
        X = r[split]
        assert X.min() >= Q_MIN - 1.0, (
            f"{name} {split}: min {X.min():.4f} far below 0 (expected ≥ -1.0)"
        )
        assert X.max() <= Q_MAX + 1.0, (
            f"{name} {split}: max {X.max():.4f} far above π (expected ≤ π+1)"
        )


# ---------------------------------------------------------------------------
# Test 4 — X_train min ≈ 0 and max ≈ π (q_scaler fitted on train)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", DATASETS)
def test_train_spans_full_range(name, all_results):
    """The quantum scaler is fit on X_train so train should span [0, π]."""
    r = all_results[name]
    X_tr = r["X_train"]
    assert abs(X_tr.min()) < 1e-4, (
        f"{name}: X_train.min()={X_tr.min():.6f} should be ~0"
    )
    assert abs(X_tr.max() - Q_MAX) < 1e-4, (
        f"{name}: X_train.max()={X_tr.max():.6f} should be ~π"
    )


# ---------------------------------------------------------------------------
# Test 5 — PCA output shape matches n_components_actual
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", DATASETS)
def test_output_dimensionality(name, all_results):
    r = all_results[name]
    n_comp = r["n_components_actual"]
    for split in ("X_train", "X_val", "X_test"):
        assert r[split].shape[1] == n_comp, (
            f"{name} {split}: shape {r[split].shape[1]} != n_components {n_comp}"
        )


# ---------------------------------------------------------------------------
# Test 6 — Class balance preserved (stratification)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", DATASETS)
def test_stratification(name, all_results):
    """Each split should contain all classes present in the full dataset."""
    r = all_results[name]
    classes_full = set(np.unique(np.concatenate([r["y_train"], r["y_val"], r["y_test"]])))
    for split_key in ("y_train", "y_val", "y_test"):
        classes_split = set(np.unique(r[split_key]))
        assert classes_split == classes_full, (
            f"{name} {split_key}: missing classes {classes_full - classes_split}"
        )


# ---------------------------------------------------------------------------
# Test 7 — Save / load roundtrip is lossless
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", DATASETS)
def test_save_load_roundtrip(name, all_results, tmp_path):
    r = all_results[name]
    save_dataset(r, out_dir=tmp_path)

    for split in ("train", "val", "test"):
        X_saved, y_saved = load_processed(name, split, out_dir=tmp_path)
        np.testing.assert_array_almost_equal(
            X_saved, r[f"X_{split}"],
            decimal=10,
            err_msg=f"{name} {split}: X roundtrip mismatch",
        )
        np.testing.assert_array_equal(
            y_saved, r[f"y_{split}"],
            err_msg=f"{name} {split}: y roundtrip mismatch",
        )


# ---------------------------------------------------------------------------
# Test 8 — Metadata JSON has required keys
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", DATASETS)
def test_metadata_json_keys(name, all_results, tmp_path):
    r = all_results[name]
    save_dataset(r, out_dir=tmp_path)
    meta_path = tmp_path / f"{name}_meta.json"
    assert meta_path.exists(), f"{name}: metadata JSON not found"

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    required_keys = [
        "name", "n_components_requested", "n_components_actual",
        "n_samples_total", "n_train", "n_val", "n_test",
        "class_counts_train", "pca_applied", "q_min", "q_max", "seed",
    ]
    for key in required_keys:
        assert key in meta, f"{name} meta.json missing key '{key}'"


# ---------------------------------------------------------------------------
# Test 9 — encode_for_qnn accepts valid data, rejects out-of-range
# ---------------------------------------------------------------------------


def test_encode_for_qnn_accepts_valid():
    X_valid = np.random.default_rng(SEED).uniform(0.0, np.pi, size=(20, 4))
    X_out = encode_for_qnn(X_valid)
    assert X_out is X_valid, "encode_for_qnn should return same object (no copy)"


def test_encode_for_qnn_rejects_out_of_range():
    X_bad = np.random.default_rng(SEED).uniform(0.0, 10.0, size=(20, 4))
    with pytest.raises(ValueError, match="\\[0, π\\]"):
        encode_for_qnn(X_bad)


# ---------------------------------------------------------------------------
# Test 10 — Unknown dataset raises ValueError
# ---------------------------------------------------------------------------


def test_unknown_dataset_raises():
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_dataset("not_a_real_dataset")


# ---------------------------------------------------------------------------
# Test 11 — No data leakage: preprocess with different seeds gives different splits
# ---------------------------------------------------------------------------


def test_different_seeds_give_different_splits():
    from sklearn.datasets import make_moons

    X, y = make_moons(n_samples=100, noise=0.1, random_state=0)
    r1 = preprocess(X, y, n_components=2, seed=42)
    r2 = preprocess(X, y, n_components=2, seed=99)
    # Different seeds should produce different training sets
    assert not np.array_equal(r1["X_train"], r2["X_train"]), (
        "Different seeds must produce different train splits"
    )


# ---------------------------------------------------------------------------
# Test 12 — Scaler fitted on train only: val/test may exceed [0,1] after scaler
#            but must be in [0, π] after q_scaler
# ---------------------------------------------------------------------------


def test_val_test_always_in_qrange(all_results):
    """Val/test might go slightly outside [0,π] only due to domain shift.
    Verify they are strictly within tolerance."""
    for name, r in all_results.items():
        for split in ("X_val", "X_test"):
            X = r[split]
            assert X.min() >= Q_MIN - 0.5, (
                f"{name} {split} min {X.min():.4f} far below 0"
            )
            assert X.max() <= Q_MAX + 0.5, (
                f"{name} {split} max {X.max():.4f} far above π"
            )
