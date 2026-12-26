"""
src/datasets/dataset_loader.py
==============================
Dataset Acquisition, Verification, and Preprocessing for Quantum & Classical Baselines
Author: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

Provides loading and verification for 6 benchmark datasets:
1. Wisconsin Breast Cancer (Diagnostic)
2. Synthetic Two Moons
3. Synthetic Make Circles
4. Fisher's Iris (Binarized 0 vs 1)
5. Wine Recognition (Binarized 0 vs 1)
6. Sonar (Mines vs. Rocks)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_breast_cancer,
    load_iris,
    load_wine,
    make_circles,
    make_moons,
)
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
SEED = 42

DATASET_METADATA: dict[str, dict[str, Any]] = {
    "breast_cancer": {
        "name": "Breast Cancer Wisconsin (Diagnostic)",
        "source": "UCI ML Repository / Scikit-Learn",
        "url": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html",
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "n_samples": 569,
        "n_features": 30,
        "n_classes": 2,
        "class_names": ["Malignant (0)", "Benign (1)"],
        "feature_types": "Continuous / Real-valued",
        "qml_relevance": "Standard clinical binary classification benchmark; tests high-dimensional PCA compression and non-linear separability.",
        "limitations": "Imbalanced class distribution (63% benign, 37% malignant); requires balanced accuracy metric.",
    },
    "moons": {
        "name": "Two Moons (Synthetic)",
        "source": "Scikit-Learn Synthetic Data Generator",
        "url": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html",
        "license": "BSD-3-Clause",
        "n_samples": 200,
        "n_features": 2,
        "n_classes": 2,
        "class_names": ["Moon A (0)", "Moon B (1)"],
        "feature_types": "Continuous / 2D coordinates",
        "qml_relevance": "Interlocking non-linear decision boundary; ideal for evaluating expressibility and data re-uploading depth.",
        "limitations": "Low-dimensional synthetic geometry; cannot validate high-dimensional feature compression.",
    },
    "circles": {
        "name": "Make Circles (Synthetic)",
        "source": "Scikit-Learn Synthetic Data Generator",
        "url": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_circles.html",
        "license": "BSD-3-Clause",
        "n_samples": 200,
        "n_features": 2,
        "n_classes": 2,
        "class_names": ["Outer Circle (0)", "Inner Circle (1)"],
        "feature_types": "Continuous / 2D coordinates",
        "qml_relevance": "Linearly non-separable radial symmetry; strictly requires non-linear feature mapping or multi-layer data re-uploading.",
        "limitations": "Symmetric artificial boundary.",
    },
    "iris": {
        "name": "Fisher's Iris (Binarized Setosa vs Versicolor)",
        "source": "UCI ML Repository / Scikit-Learn",
        "url": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html",
        "license": "Public Domain / CC0",
        "n_samples": 100,
        "n_features": 4,
        "n_classes": 2,
        "class_names": ["Setosa (0)", "Versicolor (1)"],
        "feature_types": "Continuous / Morphological measurements",
        "qml_relevance": "Canonical 4-feature dataset directly mapping to 4 qubits without compression.",
        "limitations": "Linearly separable classes; saturation occurs easily at shallow depths.",
    },
    "wine": {
        "name": "Wine Recognition (Binarized Class 0 vs 1)",
        "source": "UCI ML Repository / Scikit-Learn",
        "url": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html",
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "n_samples": 130,
        "n_features": 13,
        "n_classes": 2,
        "class_names": ["Cultivar 1 (0)", "Cultivar 2 (1)"],
        "feature_types": "Continuous / Chemical constituents",
        "qml_relevance": "Chemical feature space with correlation structures; evaluates PCA feature reduction to 4 qubits.",
        "limitations": "Relatively small sample size ($N=130$).",
    },
    "sonar": {
        "name": "Sonar (Mines vs. Rocks)",
        "source": "UCI ML Repository / OpenML (data/raw/sonar.csv)",
        "url": "https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks",
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "n_samples": 208,
        "n_features": 60,
        "n_classes": 2,
        "class_names": ["Rock (0)", "Mine (1)"],
        "feature_types": "Continuous / Sonar signal frequency returns",
        "qml_relevance": "High-dimensional ($d=60$) signal domain with challenging signal-to-noise ratio.",
        "limitations": "High feature-to-sample ratio ($60:208$); sensitive to overfitting.",
    },
}


def load_raw_dataset(name: str, seed: int = SEED) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Acquires and returns raw feature matrix X, binary labels y, and feature names."""
    if name == "breast_cancer":
        data = load_breast_cancer()
        return data.data.astype(np.float64), data.target.astype(int), list(data.feature_names)

    elif name == "moons":
        X, y = make_moons(n_samples=200, noise=0.15, random_state=seed)
        return X.astype(np.float64), y.astype(int), ["x_coord", "y_coord"]

    elif name == "circles":
        X, y = make_circles(n_samples=200, noise=0.10, factor=0.5, random_state=seed)
        return X.astype(np.float64), y.astype(int), ["x_coord", "y_coord"]

    elif name == "iris":
        data = load_iris()
        mask = data.target < 2  # Binarize to classes 0 and 1
        return data.data[mask].astype(np.float64), data.target[mask].astype(int), list(data.feature_names)

    elif name == "wine":
        data = load_wine()
        mask = data.target < 2  # Binarize to classes 0 and 1
        return data.data[mask].astype(np.float64), data.target[mask].astype(int), list(data.feature_names)

    elif name == "sonar":
        sonar_csv = RAW_DATA_DIR / "sonar.csv"
        if not sonar_csv.exists():
            raise FileNotFoundError(f"Sonar dataset not found at {sonar_csv}.")
        df = pd.read_csv(sonar_csv)
        # Last column is target ('R' for rock, 'M' for mine)
        target_col = df.columns[-1]
        X = df.iloc[:, :-1].values.astype(np.float64)
        y = (df[target_col].astype(str).str.upper() == "M").astype(int).values
        feature_names = [f"freq_band_{i}" for i in range(X.shape[1])]
        return X, y, feature_names

    else:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(DATASET_METADATA.keys())}")


def inspect_dataset_integrity(X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Inspects dataset integrity, missing values, duplicates, and class balance."""
    n_samples, n_features = X.shape
    n_missing = int(np.isnan(X).sum())
    # Duplicate check on rows
    df_temp = pd.DataFrame(X)
    n_duplicates = int(df_temp.duplicated().sum())
    unique_classes, counts = np.unique(y, return_counts=True)
    class_dist = {int(c): int(cnt) for c, cnt in zip(unique_classes, counts, strict=False)}

    return {
        "n_samples": n_samples,
        "n_features": n_features,
        "n_missing": n_missing,
        "n_duplicates": n_duplicates,
        "class_distribution": class_dist,
        "balance_ratio": round(min(counts) / max(counts), 4) if len(counts) > 1 else 1.0,
    }


def prepare_stratified_splits(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = SEED,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Partitions data into stratified 70/15/15 train/val/test splits."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5

    # First split off train
    test_val_ratio = val_ratio + test_ratio
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_val_ratio, random_state=seed, stratify=y
    )

    # Split remaining into val and test
    relative_test_ratio = test_ratio / test_val_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test_ratio, random_state=seed, stratify=y_temp
    )

    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }


def preprocess_features(
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    n_components: int | None = 4,
    scale_to_quantum_angles: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    r"""Fits scalers and PCA EXCLUSIVELY on training data, transforming val and test.

    Returns dict containing:
    - 'full': StandardScaler-normalized full-dimensional features.
    - 'reduced': PCA-reduced and MinMax-scaled $[0, \pi]$ quantum-compatible features.
    - 'labels': binary target labels.
    """
    X_tr, y_tr = splits["train"]
    X_va, y_va = splits["val"]
    X_te, y_te = splits["test"]

    # 1. Standard Scaler for full classical features
    scaler = StandardScaler()
    X_tr_full = scaler.fit_transform(X_tr)
    X_va_full = scaler.transform(X_va)
    X_te_full = scaler.transform(X_te)

    # 2. PCA Dimensionality Reduction
    orig_dim = X_tr.shape[1]
    if n_components is not None and n_components < orig_dim:
        pca = PCA(n_components=n_components, random_state=SEED)
        X_tr_pca = pca.fit_transform(X_tr_full)
        X_va_pca = pca.transform(X_va_full)
        X_te_pca = pca.transform(X_te_full)
    else:
        X_tr_pca = X_tr_full.copy()
        X_va_pca = X_va_full.copy()
        X_te_pca = X_te_full.copy()

    # 3. Quantum Angle Scaling to [0, pi]
    if scale_to_quantum_angles:
        q_scaler = MinMaxScaler(feature_range=(0.0, np.pi))
        X_tr_reduced = q_scaler.fit_transform(X_tr_pca)
        X_va_reduced = q_scaler.transform(X_va_pca)
        X_te_reduced = q_scaler.transform(X_te_pca)
    else:
        X_tr_reduced = X_tr_pca
        X_va_reduced = X_va_pca
        X_te_reduced = X_te_pca

    return {
        "full": {"train": X_tr_full, "val": X_va_full, "test": X_te_full},
        "reduced": {"train": X_tr_reduced, "val": X_va_reduced, "test": X_te_reduced},
        "labels": {"train": y_tr, "val": y_va, "test": y_te},
    }
