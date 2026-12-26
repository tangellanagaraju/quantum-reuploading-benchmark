"""
Phase 8 — Dataset Preparation and Leakage-Free Preprocessing
=============================================================

This module loads, preprocesses, and saves 5 benchmark datasets used in the
Noise-Aware Adaptive Data Re-Uploading research.

Datasets
--------
1. iris         — 4 features, 3 classes (we binarise to classes 0 vs 1)
2. breast_cancer — 30 features, 2 classes (malignant vs benign)
3. moons        — 2 features, 2 classes (synthetic non-linear)
4. circles      — 2 features, 2 classes (synthetic non-linear)
5. digits       — 64 features, 10 classes (we keep 2 classes: 0 vs 1 for QML)

Design Decisions (all justified for QML)
-----------------------------------------
* MinMax normalisation to [0, π]:  quantum rotation gates (RX, RY, RZ) accept
  angles in [0, 2π].  Mapping to [0, π] avoids aliasing at 2π and uses the
  full expressive range of single-qubit rotations.

* PCA dimensionality reduction:    QML circuits use n_qubits features.
  High-dimensional datasets are compressed to n_components = n_qubits (2 or 4).
  PCA is fit ONLY on the training split to prevent data leakage.

* Stratified 60 / 20 / 20 split:  preserves class balance across splits.
  Fixed seed SEED = 42 for full reproducibility.

* Leakage prevention:  scaler and PCA fitted on X_train only, then applied to
  val and test.  No test-set information is used anywhere during preprocessing.

Output
------
Saved to data/processed/{name}_{split}.npy and {name}_{split}_labels.npy
Metadata saved to data/processed/{name}_meta.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    load_iris,
    make_circles,
    make_moons,
)
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
SEED = 42
SPLITS = ("train", "val", "test")

# Angle range for quantum encoding
Q_MIN: float = 0.0
Q_MAX: float = float(np.pi)

# Default number of PCA components (matches default qubit count in experiments)
DEFAULT_N_COMPONENTS = 4


# ---------------------------------------------------------------------------
# Raw dataset loaders
# ---------------------------------------------------------------------------


def _load_iris_binary() -> tuple[np.ndarray, np.ndarray]:
    """Iris dataset, binarised to classes 0 vs 1 (setosa vs versicolor).

    Returns
    -------
    X : ndarray of shape (100, 4)
    y : ndarray of shape (100,), values in {0, 1}
    """
    data = load_iris()
    mask = data.target < 2  # keep only classes 0 and 1
    return data.data[mask].astype(np.float64), data.target[mask]


def _load_breast_cancer() -> tuple[np.ndarray, np.ndarray]:
    """Breast Cancer Wisconsin dataset (binary classification).

    Returns
    -------
    X : ndarray of shape (569, 30)
    y : ndarray of shape (569,), values in {0, 1}
    """
    data = load_breast_cancer()
    return data.data.astype(np.float64), data.target


def _load_moons() -> tuple[np.ndarray, np.ndarray]:
    """Two-moons synthetic dataset (binary, non-linear boundary).

    Returns
    -------
    X : ndarray of shape (300, 2)
    y : ndarray of shape (300,)
    """
    X, y = make_moons(n_samples=300, noise=0.15, random_state=SEED)
    return X.astype(np.float64), y


def _load_circles() -> tuple[np.ndarray, np.ndarray]:
    """Concentric-circles synthetic dataset (binary, non-linear boundary).

    Returns
    -------
    X : ndarray of shape (300, 2)
    y : ndarray of shape (300,)
    """
    X, y = make_circles(n_samples=300, noise=0.1, factor=0.5, random_state=SEED)
    return X.astype(np.float64), y


def _load_digits_binary() -> tuple[np.ndarray, np.ndarray]:
    """Digits dataset, binarised to classes 0 vs 1.

    Returns
    -------
    X : ndarray of shape (360, 64)
    y : ndarray of shape (360,), values in {0, 1}
    """
    data = load_digits()
    mask = data.target < 2  # keep digits 0 and 1 only
    return data.data[mask].astype(np.float64), data.target[mask]


# Registry: name → loader function
_LOADERS: dict[str, Any] = {
    "iris": _load_iris_binary,
    "breast_cancer": _load_breast_cancer,
    "moons": _load_moons,
    "circles": _load_circles,
    "digits": _load_digits_binary,
}


# ---------------------------------------------------------------------------
# Core preprocessing
# ---------------------------------------------------------------------------


def preprocess(
    X: np.ndarray,
    y: np.ndarray,
    n_components: int = DEFAULT_N_COMPONENTS,
    test_size: float = 0.20,
    val_size: float = 0.20,
    seed: int = SEED,
) -> dict[str, Any]:
    """Split, normalise, and (optionally) PCA-reduce a dataset.

    Steps (all leakage-free)
    ------------------------
    1. Stratified split into train / val / test using *only* indices.
    2. Fit MinMaxScaler on X_train → transform X_train, X_val, X_test.
    3. If original feature count > n_components:
         Fit PCA(n_components) on X_train_scaled → transform all splits.
    4. Scale PCA output (or scaled output) to [Q_MIN, Q_MAX] using a second
       MinMaxScaler fitted on X_train only.

    Parameters
    ----------
    X : ndarray, shape (N, F)
    y : ndarray, shape (N,)
    n_components : int
        Target feature count after PCA.  Set to original feature count or
        None to skip PCA (for datasets already at 2 features).
    test_size, val_size : float
        Fractions of the total dataset.  val is carved from the non-test part.
    seed : int

    Returns
    -------
    dict with keys: X_train, X_val, X_test, y_train, y_val, y_test,
                    scaler, pca (or None), q_scaler, n_components_actual,
                    n_samples_total, class_counts_train
    """
    n_total = len(y)

    # --- Split 1: separate test set ---
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # --- Split 2: carve validation from the remaining data ---
    # val_size is fraction of TOTAL, so recalculate fraction of remainder
    val_frac = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_frac, stratify=y_tmp, random_state=seed
    )

    # --- Step 1: MinMax scale to [0, 1] (fit on train only) ---
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # --- Step 2: PCA (only if needed) ---
    pca = None
    n_features = X_train_s.shape[1]
    n_components_actual = min(n_components, n_features)

    if n_features > n_components_actual:
        pca = PCA(n_components=n_components_actual, random_state=seed)
        X_train_p = pca.fit_transform(X_train_s)
        X_val_p = pca.transform(X_val_s)
        X_test_p = pca.transform(X_test_s)
    else:
        # Already at or below target dimensionality — keep as-is
        X_train_p = X_train_s
        X_val_p = X_val_s
        X_test_p = X_test_s
        n_components_actual = n_features

    # --- Step 3: Scale PCA output to [Q_MIN, Q_MAX] (fit on train only) ---
    q_scaler = MinMaxScaler(feature_range=(Q_MIN, Q_MAX))
    X_train_q = q_scaler.fit_transform(X_train_p)
    X_val_q = q_scaler.transform(X_val_p)
    X_test_q = q_scaler.transform(X_test_p)

    # --- Compute class distribution for diagnostics ---
    unique, counts = np.unique(y_train, return_counts=True)
    class_counts_train = dict(zip(unique.tolist(), counts.tolist(), strict=False))

    return {
        "X_train": X_train_q,
        "X_val": X_val_q,
        "X_test": X_test_q,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "scaler": scaler,
        "pca": pca,
        "q_scaler": q_scaler,
        "n_components_actual": n_components_actual,
        "n_samples_total": n_total,
        "class_counts_train": class_counts_train,
        "pca_explained_variance_ratio": (
            pca.explained_variance_ratio_.tolist() if pca is not None else None
        ),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_dataset(
    name: str,
    n_components: int = DEFAULT_N_COMPONENTS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Load and preprocess a named dataset.

    Parameters
    ----------
    name : str
        One of: 'iris', 'breast_cancer', 'moons', 'circles', 'digits'.
    n_components : int
        Target dimensionality after PCA (should equal planned qubit count).
    seed : int

    Returns
    -------
    result dict (same as preprocess()) plus 'name' and 'n_components_requested'.
    """
    if name not in _LOADERS:
        raise ValueError(
            f"Unknown dataset '{name}'. Available: {sorted(_LOADERS.keys())}"
        )

    X, y = _LOADERS[name]()
    result = preprocess(X, y, n_components=n_components, seed=seed)
    result["name"] = name
    result["n_components_requested"] = n_components
    return result


def encode_for_qnn(X: np.ndarray) -> np.ndarray:
    """Return data already in [0, π] quantum-encoding range.

    After ``load_dataset`` / ``preprocess`` the data is already in [0, π].
    This function is a no-op provided as a named hook so downstream code can
    call ``encode_for_qnn(X_train)`` and the intent is explicit.

    Parameters
    ----------
    X : ndarray, shape (N, n_qubits)
        Pre-processed features in [0, π].

    Returns
    -------
    X unchanged (same object).
    """
    if not (np.all(X >= 0.0) and np.all(X <= float(np.pi) + 1e-8)):
        raise ValueError(
            "encode_for_qnn: data not in expected [0, π] range. "
            "Ensure load_dataset() was used first."
        )
    return X


def save_dataset(result: dict[str, Any], out_dir: Path | None = None) -> Path:
    """Save processed splits to .npy files and metadata to JSON.

    Parameters
    ----------
    result : dict
        Output of load_dataset().
    out_dir : Path, optional
        Target directory.  Defaults to data/processed/.

    Returns
    -------
    out_dir (Path)
    """
    if out_dir is None:
        out_dir = DATA_DIR
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    name = result["name"]

    # Save arrays
    for split in SPLITS:
        np.save(out_dir / f"{name}_{split}.npy", result[f"X_{split}"])
        np.save(out_dir / f"{name}_{split}_labels.npy", result[f"y_{split}"])

    # Save metadata (JSON-serialisable subset only)
    meta = {
        "name": name,
        "n_components_requested": result["n_components_requested"],
        "n_components_actual": result["n_components_actual"],
        "n_samples_total": result["n_samples_total"],
        "n_train": int(len(result["y_train"])),
        "n_val": int(len(result["y_val"])),
        "n_test": int(len(result["y_test"])),
        "class_counts_train": result["class_counts_train"],
        "pca_applied": result["pca"] is not None,
        "pca_explained_variance_ratio": result["pca_explained_variance_ratio"],
        "q_min": Q_MIN,
        "q_max": Q_MAX,
        "seed": SEED,
        "feature_range": [Q_MIN, Q_MAX],
        "feature_min_actual": float(result["X_train"].min()),
        "feature_max_actual": float(result["X_train"].max()),
    }

    meta_path = out_dir / f"{name}_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return out_dir


def load_processed(
    name: str,
    split: str,
    out_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load previously saved split from disk.

    Parameters
    ----------
    name : str
        Dataset name, e.g. 'iris'.
    split : str
        One of 'train', 'val', 'test'.
    out_dir : Path, optional

    Returns
    -------
    X : ndarray, shape (N, n_components)
    y : ndarray, shape (N,)
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got '{split}'")
    if out_dir is None:
        out_dir = DATA_DIR
    out_dir = Path(out_dir)
    X = np.load(out_dir / f"{name}_{split}.npy")
    y = np.load(out_dir / f"{name}_{split}_labels.npy")
    return X, y


# ---------------------------------------------------------------------------
# CLI entry-point: run as script to preprocess all 5 datasets
# ---------------------------------------------------------------------------


def _run_all(n_components: int = DEFAULT_N_COMPONENTS) -> None:
    """Preprocess and save all 5 datasets.  Called from __main__ block."""

    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(PROJECT_ROOT / "results" / ".matplotlib"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("=" * 60)
    print("Phase 8 — Dataset Preprocessing")
    print(f"n_components = {n_components}, SEED = {SEED}")
    print("=" * 60)

    summary_rows = []

    for name in sorted(_LOADERS.keys()):
        print(f"\n[{name}] Loading and preprocessing …")
        result = load_dataset(name, n_components=n_components)
        save_dataset(result)

        n_tr = len(result["y_train"])
        n_va = len(result["y_val"])
        n_te = len(result["y_test"])
        total = result["n_samples_total"]
        dim = result["n_components_actual"]
        pca_var = result["pca_explained_variance_ratio"]
        var_str = (
            f"{sum(pca_var)*100:.1f}%" if pca_var else "N/A (no PCA)"
        )

        print(f"  Total samples  : {total}")
        print(f"  Train / Val / Test : {n_tr} / {n_va} / {n_te}")
        print(f"  Features after PCA : {dim}")
        print(f"  PCA variance retained : {var_str}")
        print(f"  X_train range  : [{result['X_train'].min():.4f}, "
              f"{result['X_train'].max():.4f}]")
        print(f"  Class distribution (train): {result['class_counts_train']}")

        summary_rows.append(
            {
                "dataset": name,
                "n_total": total,
                "n_train": n_tr,
                "n_val": n_va,
                "n_test": n_te,
                "n_features": dim,
                "pca_variance_retained": var_str,
                "class_counts_train": str(result["class_counts_train"]),
            }
        )

    # --- Save summary CSV ---
    import csv

    csv_path = PROJECT_ROOT / "results" / "tables" / "dataset_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSummary CSV saved → {csv_path}")

    # --- Visualise: distribution of each dataset after encoding ---
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    palette = {0: "#2196F3", 1: "#F44336", 2: "#4CAF50"}

    for idx, row in enumerate(summary_rows):
        name = row["dataset"]
        X_tr, y_tr = load_processed(name, "train")
        ax = axes[idx]

        # Plot first two PCA dimensions
        for cls in np.unique(y_tr):
            mask = y_tr == cls
            ax.scatter(
                X_tr[mask, 0],
                X_tr[mask, 1],
                label=f"Class {cls}",
                alpha=0.65,
                s=22,
                color=palette.get(int(cls), "gray"),
            )

        ax.set_title(f"{name}  (n={row['n_train']} train)", fontsize=10)
        ax.set_xlabel("Feature 1 (PCA dim 0) [0, π]", fontsize=8)
        ax.set_ylabel("Feature 2 (PCA dim 1) [0, π]", fontsize=8)
        ax.legend(fontsize=7, loc="best")
        ax.set_xlim(-0.1, float(np.pi) + 0.1)
        ax.set_ylim(-0.1, float(np.pi) + 0.1)
        ax.grid(True, alpha=0.3)

    # Hide unused subplot
    if len(summary_rows) < len(axes):
        for ax in axes[len(summary_rows):]:
            ax.set_visible(False)

    fig.suptitle(
        "Phase 8 — Dataset Feature Distributions After Quantum Encoding\n"
        "MinMax → PCA → MinMax to [0, π]",
        fontsize=12,
    )
    plt.tight_layout()

    fig_base = PROJECT_ROOT / "results" / "figures"
    for ext in ("png", "svg"):
        fp = fig_base / f"phase8_dataset_distributions.{ext}"
        plt.savefig(fp, dpi=300 if ext == "png" else None, bbox_inches="tight")
        print(f"Figure saved → {fp}")
    plt.close("all")

    print("\n✅  Phase 8 preprocessing complete.")
    print(f"    Splits saved to: {DATA_DIR}")


if __name__ == "__main__":
    _n = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_N_COMPONENTS
    _run_all(_n)
