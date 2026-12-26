"""
src/datasets/banknote_v3_2.py
=============================
Protocol v3.2 Real-World Tabular Benchmark Loader:
UCI Banknote Authentication (ID 267, CC BY 4.0, Volker Lohweg, 2012).

Key integrity guarantees:
1. Loads strictly from verified local raw file `data/raw/data_banknote_authentication.txt`
   (SHA-256 verified against UCI Machine Learning Repository ID 267).
2. Removes all 24 exact duplicate rows BEFORE stratified splitting (1,372 -> 1,348 unique rows),
   eliminating exact-duplicate leakage across train/validation/test partitions.
3. Enforces held-out test lock (`allow_test=False` by default).
4. Fits `StandardScaler` and `MinMaxScaler((0, pi))` exclusively on `X_train` (no PCA required
   since raw feature dimension d = 4 maps 1:1 to n_qubits = 4).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BANKNOTE_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "data_banknote_authentication.txt"
BANKNOTE_EXPECTED_SHA256 = "d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9"

BANKNOTE_METADATA: dict[str, Any] = {
    "dataset_id": "banknote_authentication",
    "name": "UCI Banknote Authentication",
    "uci_id": 267,
    "creator": "Volker Lohweg (Ostwestfalen-Lippe University of Applied Sciences)",
    "url": "https://archive.ics.uci.edu/dataset/267/banknote+authentication",
    "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
    "raw_rows": 1372,
    "exact_duplicate_rows_removed": 24,
    "deduplicated_rows": 1348,
    "n_features": 4,
    "n_qubits": 4,
    "feature_names": ["variance", "skewness", "curtosis", "entropy"],
    "class_names": ["Genuine (0)", "Forged (1)"],
    "dedup_class_counts": {0: 738, 1: 610},
    "raw_sha256": BANKNOTE_EXPECTED_SHA256,
    "historical_project_exposure": "ZERO (newly added in Protocol v3.2; absent from Phases 1-13E runs)",
}


def load_deduplicated_banknote(verify_sha256: bool = True) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load, verify, and deduplicate UCI Banknote Authentication data before splitting."""
    if not BANKNOTE_RAW_PATH.exists():
        raise FileNotFoundError(
            f"Raw UCI Banknote file not found at {BANKNOTE_RAW_PATH}. "
            "Download from https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt"
        )
    actual_sha = hashlib.sha256(BANKNOTE_RAW_PATH.read_bytes()).hexdigest()
    if verify_sha256 and actual_sha != BANKNOTE_EXPECTED_SHA256:
        raise ValueError(f"Banknote raw SHA-256 mismatch: expected {BANKNOTE_EXPECTED_SHA256}, got {actual_sha}")

    df_raw = pd.read_csv(
        BANKNOTE_RAW_PATH,
        header=None,
        names=["variance", "skewness", "curtosis", "entropy", "class"],
    )
    if int(df_raw.isna().sum().sum()) != 0:
        raise ValueError("Unexpected NaN values detected in UCI Banknote dataset")

    n_dups = int(df_raw.duplicated().sum())
    df_clean = df_raw.drop_duplicates().reset_index(drop=True)
    if int(df_clean.duplicated(subset=["variance", "skewness", "curtosis", "entropy"]).sum()) != 0:
        raise ValueError("Feature-identical rows with conflicting labels remain after deduplication")

    X = df_clean[["variance", "skewness", "curtosis", "entropy"]].to_numpy(dtype=np.float64)
    y = df_clean["class"].to_numpy(dtype=np.int64)
    meta = dict(BANKNOTE_METADATA)
    meta["observed_raw_rows"] = len(df_raw)
    meta["observed_duplicates_removed"] = n_dups
    meta["observed_deduplicated_rows"] = len(df_clean)
    return X, y, meta


def prepare_banknote_v3_2_splits(
    seed: int = 42,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    allow_test: bool = False,
) -> dict[str, Any]:
    """
    Create leakage-safe 60/20/20 stratified partitions from deduplicated Banknote rows.
    By default (`allow_test=False`), `test` arrays are withheld (`None`) while still verifying
    split sizes, hash integrity, and zero cross-split duplicate rows.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("Split ratios must sum to 1.0")

    X, y, meta = load_deduplicated_banknote(verify_sha256=True)
    indices = np.arange(len(X))

    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices,
        y,
        test_size=(val_ratio + test_ratio),
        stratify=y,
        random_state=seed,
    )
    rel_test = test_ratio / (val_ratio + test_ratio)
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp,
        y_temp,
        test_size=rel_test,
        stratify=y_temp,
        random_state=seed,
    )

    # Disjointness & duplicate leakage assertion
    set_tr, set_va, set_te = set(idx_train.tolist()), set(idx_val.tolist()), set(idx_test.tolist())
    if (set_tr & set_va) or (set_tr & set_te) or (set_va & set_te):
        raise RuntimeError("Split index overlap detected in Banknote partitioning")

    def _row_set(idxs: np.ndarray) -> set[bytes]:
        return {np.ascontiguousarray(X[i]).tobytes() for i in idxs}

    r_tr, r_va, r_te = _row_set(idx_train), _row_set(idx_val), _row_set(idx_test)
    if (r_tr & r_va) or (r_tr & r_te) or (r_va & r_te):
        raise RuntimeError("Identical feature vector leaked across Banknote splits")

    scaler = StandardScaler()
    X_tr_std = scaler.fit_transform(X[idx_train])
    X_va_std = scaler.transform(X[idx_val])

    angle_scaler = MinMaxScaler(feature_range=(0.0, float(np.pi)))
    X_tr_ang = angle_scaler.fit_transform(X_tr_std)
    X_va_ang = angle_scaler.transform(X_va_std)

    test_payload: tuple[np.ndarray, np.ndarray] | None = None
    if allow_test:
        X_te_ang = angle_scaler.transform(scaler.transform(X[idx_test]))
        test_payload = (X_te_ang, y_test)

    train_hash = hashlib.sha256(np.ascontiguousarray(X[idx_train]).tobytes() + np.ascontiguousarray(y_train).tobytes()).hexdigest()
    val_hash = hashlib.sha256(np.ascontiguousarray(X[idx_val]).tobytes() + np.ascontiguousarray(y_val).tobytes()).hexdigest()
    test_hash = hashlib.sha256(np.ascontiguousarray(X[idx_test]).tobytes() + np.ascontiguousarray(y_test).tobytes()).hexdigest()

    return {
        "raw_splits": {
            "train": (X[idx_train], y_train),
            "val": (X[idx_val], y_val),
            "test": (X[idx_test], y_test) if allow_test else None,
        },
        "quantum_angles": {
            "train": (X_tr_ang, y_train),
            "val": (X_va_ang, y_val),
            "test": test_payload,
        },
        "indices": {
            "train": idx_train,
            "val": idx_val,
            "test_sha256_locked": test_hash,
        },
        "counts": {
            "total_deduplicated": len(X),
            "train": len(idx_train),
            "val": len(idx_val),
            "test": len(idx_test),
        },
        "hashes": {
            "train_sha256": train_hash,
            "val_sha256": val_hash,
            "test_sha256": test_hash,
        },
        "test_locked": not allow_test,
        "meta": meta,
    }
