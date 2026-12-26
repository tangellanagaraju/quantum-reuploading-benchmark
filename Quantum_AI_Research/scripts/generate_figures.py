"""
scripts/generate_figures.py
===========================
Scientific Visualization Suite for Phase 4 EDA and Classical Benchmarks
Author: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "results" / "logs" / ".mplconfig"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402
from src.classical_models import (  # noqa: E402
    build_classical_mlp,
    predict_pytorch_dnn,
    train_gradient_boosting,
    train_logistic_regression,
    train_mlp,
    train_pytorch_dnn,
    train_random_forest,
    train_rff,
    train_svm,
    tune_svm,
)
from src.datasets import (  # noqa: E402
    DATASET_METADATA,
    load_raw_dataset,
    prepare_stratified_splits,
    preprocess_features,
)

FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Exploratory Data Analysis (EDA) Figures
# ---------------------------------------------------------------------------


def generate_eda_class_distribution() -> None:
    """Generates class balance bar chart across all 6 benchmark datasets."""
    datasets = ["breast_cancer", "moons", "circles", "iris", "wine", "sonar"]
    names = [DATASET_METADATA[d]["name"].split("(")[0].strip() for d in datasets]

    class_0_counts = []
    class_1_counts = []

    for d in datasets:
        _, y, _ = load_raw_dataset(d)
        class_0_counts.append(int(np.sum(y == 0)))
        class_1_counts.append(int(np.sum(y == 1)))

    x = np.arange(len(datasets))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 4.5))
    rects1 = ax.bar(x - width / 2, class_0_counts, width, label="Class 0 (Negative)", color="#1976D2")
    rects2 = ax.bar(x + width / 2, class_1_counts, width, label="Class 1 (Positive)", color="#FF7043")

    ax.set_ylabel("Sample Count", fontsize=11)
    ax.set_title("Class Distribution Across All 6 Benchmark Datasets", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9.5)
    ax.legend(fontsize=9.5)
    ax.grid(True, alpha=0.3, axis="y")

    # Add count labels on top of bars
    for rects in [rects1, rects2]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height}", xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_class_distribution.png", dpi=300)
    fig.savefig(FIGURES_DIR / "eda_class_distribution.svg")
    plt.close(fig)
    print(f"[Figure] Saved: {FIGURES_DIR / 'eda_class_distribution.png'}")


def generate_eda_pca_2d_projections() -> None:
    """Generates 2D PCA projections across all 6 datasets."""
    datasets = ["breast_cancer", "moons", "circles", "iris", "wine", "sonar"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for idx, dname in enumerate(datasets):
        ax = axes[idx]
        X, y, _ = load_raw_dataset(dname)
        if X.shape[1] > 2:
            pca = PCA(n_components=2, random_state=42)
            X_2d = pca.fit_transform(X)
            var_exp = pca.explained_variance_ratio_.sum() * 100
            subtitle = f"PCA (Var: {var_exp:.1f}%)"
        else:
            X_2d = X
            subtitle = "Raw Coordinates"

        ax.scatter(X_2d[y == 0, 0], X_2d[y == 0, 1], c="#1976D2", label="Class 0", alpha=0.7, edgecolors="k", s=35)
        ax.scatter(X_2d[y == 1, 0], X_2d[y == 1, 1], c="#E53935", label="Class 1", alpha=0.7, edgecolors="k", s=35)
        ax.set_title(f"{DATASET_METADATA[dname]['name'].split('(')[0].strip()}\n({subtitle})", fontsize=10.5)
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("2D Feature Projections of Benchmark Datasets", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_pca_2d_projections.png", dpi=300)
    fig.savefig(FIGURES_DIR / "eda_pca_2d_projections.svg")
    plt.close(fig)
    print(f"[Figure] Saved: {FIGURES_DIR / 'eda_pca_2d_projections.png'}")


def generate_eda_correlation_heatmaps() -> None:
    """Generates correlation heatmaps for feature spaces."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    selected = ["moons", "wine", "breast_cancer"]

    for idx, dname in enumerate(selected):
        ax = axes[idx]
        X, _, names = load_raw_dataset(dname)
        # If > 10 features, take first 8 for visual clarity
        if X.shape[1] > 8:
            X_sub = X[:, :8]
            names_sub = names[:8]
        else:
            X_sub = X
            names_sub = names

        corr = np.corrcoef(X_sub.T)
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_title(f"Correlation: {DATASET_METADATA[dname]['name'].split('(')[0].strip()}", fontsize=11)
        ax.set_xticks(range(len(names_sub)))
        ax.set_yticks(range(len(names_sub)))
        ax.set_xticklabels([n[:8] for n in names_sub], rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels([n[:8] for n in names_sub], fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_correlation_matrices.png", dpi=300)
    fig.savefig(FIGURES_DIR / "eda_correlation_matrices.svg")
    plt.close(fig)
    print(f"[Figure] Saved: {FIGURES_DIR / 'eda_correlation_matrices.png'}")


def generate_eda_feature_boxplots() -> None:
    """Generates boxplots showing feature normalization before and after [0, pi] scaling."""
    X_raw, _, _ = load_raw_dataset("breast_cancer")
    # Take first 4 features
    raw_sub = X_raw[:, :4]
    # Scaled to [0, pi]
    from sklearn.preprocessing import MinMaxScaler
    scaled_sub = MinMaxScaler(feature_range=(0, np.pi)).fit_transform(raw_sub)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].boxplot(raw_sub, tick_labels=["Radius", "Texture", "Perimeter", "Area"])
    axes[0].set_title("Raw Feature Ranges (Varying Scales & Outliers)", fontsize=11)
    axes[0].set_ylabel("Raw Feature Value", fontsize=10)
    axes[0].grid(True, alpha=0.3)

    axes[1].boxplot(scaled_sub, tick_labels=["Radius", "Texture", "Perimeter", "Area"])
    axes[1].set_title(r"Quantum-Compatible Feature Ranges (Scaled to $[0, \pi]$)", fontsize=11)
    axes[1].set_ylabel("Quantum Angle (Radians)", fontsize=10)
    axes[1].axhline(np.pi, color="red", linestyle="--", alpha=0.7, label=r"$\pi$ limit")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_feature_boxplots.png", dpi=300)
    fig.savefig(FIGURES_DIR / "eda_feature_boxplots.svg")
    plt.close(fig)
    print(f"[Figure] Saved: {FIGURES_DIR / 'eda_feature_boxplots.png'}")


# ---------------------------------------------------------------------------
# 2. Classical Benchmark Figures (Task 10)
# ---------------------------------------------------------------------------


def generate_classical_accuracy_and_f1_comparison() -> None:
    """Generates performance comparison charts across models and feature spaces."""
    csv_file = TABLES_DIR / "classical_baseline_results.csv"
    if not csv_file.exists():
        print(f"Warning: {csv_file} does not exist.")
        return

    with open(csv_file, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    models = [
        "Logistic Regression",
        "SVM (RBF Kernel)",
        "Random Forest",
        "Gradient Boosting",
        "Standard MLP",
        "Random Fourier Features (RFF)",
        "Parameter-Matched NN",
    ]

    short_models = ["LogReg", "SVM (RBF)", "RandFor", "GradBoost", "Std MLP", "RFF", "Matched NN"]

    # Figure 1: Accuracy on Breast Cancer (Full vs Reduced)
    bc_full_acc = []
    bc_red_acc = []
    bc_full_err = []
    bc_red_err = []

    for m in models:
        sub_f = [float(r["accuracy"]) for r in rows if r["dataset"] == "breast_cancer" and r["feature_mode"] == "full" and r["model"] == m]
        sub_r = [float(r["accuracy"]) for r in rows if r["dataset"] == "breast_cancer" and r["feature_mode"] == "reduced" and r["model"] == m]
        bc_full_acc.append(np.mean(sub_f))
        bc_red_acc.append(np.mean(sub_r))
        bc_full_err.append(np.std(sub_f))
        bc_red_err.append(np.std(sub_r))

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2, bc_full_acc, width, yerr=bc_full_err, capsize=4, label="Full Raw Features (30 Dim)", color="#2E7D32")
    ax.bar(x + width / 2, bc_red_acc, width, yerr=bc_red_err, capsize=4, label=r"Quantum-Reduced Features ($4\text{ PCA} \to [0, \pi]$)", color="#1565C0")

    ax.set_ylabel("Validation Accuracy (Mean ± Std, 5 Seeds)", fontsize=11)
    ax.set_title("Wisconsin Breast Cancer: Classical Model Performance (Full vs. Quantum-Reduced)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_models, fontsize=10)
    ax.set_ylim(0.85, 1.01)
    ax.legend(fontsize=9.5, loc="lower right")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "classical_accuracy_comparison.png", dpi=300)
    fig.savefig(FIGURES_DIR / "classical_accuracy_comparison.svg")
    plt.close(fig)
    print(f"[Figure] Saved: {FIGURES_DIR / 'classical_accuracy_comparison.png'}")

    # Figure 2: Delta plot Full vs Reduced
    fig_d, ax_d = plt.subplots(figsize=(9, 4.5))
    deltas = np.array(bc_full_acc) - np.array(bc_red_acc)
    colors = ["#D32F2F" if d > 0 else "#388E3C" for d in deltas]

    ax_d.bar(short_models, deltas * 100, color=colors, width=0.5)
    ax_d.axhline(0, color="black", linewidth=0.8)
    ax_d.set_ylabel("Accuracy Penalty from 4-PCA Compression (%)", fontsize=11)
    ax_d.set_title("Dimensionality Reduction Penalty: Full (30D) vs. Quantum-Compatible (4D)", fontsize=12, fontweight="bold")
    ax_d.grid(True, alpha=0.3, axis="y")

    for i, d in enumerate(deltas):
        ax_d.annotate(f"{d * 100:+.2f}%", xy=(i, d * 100), xytext=(0, 4 if d >= 0 else -12),
                      textcoords="offset points", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    fig_d.savefig(FIGURES_DIR / "classical_full_vs_reduced.png", dpi=300)
    fig_d.savefig(FIGURES_DIR / "classical_full_vs_reduced.svg")
    plt.close(fig_d)
    print(f"[Figure] Saved: {FIGURES_DIR / 'classical_full_vs_reduced.png'}")


def generate_classical_training_time_and_params() -> None:
    """Visualizes training latency and parameter scale across classical baselines."""
    csv_file = TABLES_DIR / "classical_baseline_results.csv"
    if not csv_file.exists():
        return

    with open(csv_file, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    models = [
        "Logistic Regression",
        "SVM (RBF Kernel)",
        "Random Forest",
        "Gradient Boosting",
        "Standard MLP",
        "Random Fourier Features (RFF)",
        "Parameter-Matched NN",
    ]
    short_models = ["LogReg", "SVM (RBF)", "RandFor", "GradBoost", "Std MLP", "RFF", "Matched NN"]

    train_times = []
    params = []

    for m in models:
        sub = [r for r in rows if r["dataset"] == "breast_cancer" and r["feature_mode"] == "reduced" and r["model"] == m]
        times = [float(r["train_time_s"]) for r in sub]
        train_times.append(np.mean(times))
        params.append(int(sub[0]["n_params"]))

    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(models))

    color = "#1565C0"
    ax1.set_xlabel("Classical Model", fontsize=11)
    ax1.set_ylabel("Training Time (seconds, log-scale)", color=color, fontsize=11)
    ax1.bar(x - 0.2, train_times, width=0.4, color=color, label="Train Time (s)")
    ax1.set_yscale("log")
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_models, fontsize=9.5)

    ax2 = ax1.twinx()
    color2 = "#E65100"
    ax2.set_ylabel("Trainable Parameters / Nodes (log-scale)", color=color2, fontsize=11)
    ax2.plot(x + 0.2, params, "o--", color=color2, linewidth=2, markersize=8, label="Model Complexity (Params)")
    ax2.set_yscale("log")
    ax2.tick_params(axis="y", labelcolor=color2)

    plt.title("Classical Baseline Resource Complexity & Training Latency", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "classical_training_time.png", dpi=300)
    fig.savefig(FIGURES_DIR / "classical_training_time.svg")
    plt.close(fig)
    print(f"[Figure] Saved: {FIGURES_DIR / 'classical_training_time.png'}")


def generate_classical_roc_curves() -> None:
    """Generates ROC curves for all classical models on Wisconsin Breast Cancer validation set."""
    X_raw, y_raw, _ = load_raw_dataset("breast_cancer")
    splits = prepare_stratified_splits(X_raw, y_raw, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
    processed = preprocess_features(splits, n_components=4, scale_to_quantum_angles=True)

    X_tr = processed["reduced"]["train"]
    y_tr = processed["labels"]["train"]
    X_va = processed["reduced"]["val"]
    y_va = processed["labels"]["val"]

    models_dict = {
        "Logistic Regression": train_logistic_regression(X_tr, y_tr, random_state=42),
        "SVM (RBF Kernel)": train_svm(X_tr, y_tr, tune_svm(X_tr, y_tr, n_trials=10)["best_params"]),
        "Random Forest": train_random_forest(X_tr, y_tr, random_state=42),
        "Gradient Boosting": train_gradient_boosting(X_tr, y_tr, random_state=42),
        "Standard MLP": train_mlp(build_classical_mlp(4, (16, 8), random_state=42), X_tr, y_tr),
        "Random Fourier Features": train_rff(X_tr, y_tr, n_components=64),
    }

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, clf in models_dict.items():
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_va)[:, 1]
        elif hasattr(clf, "decision_function"):
            dfunc = clf.decision_function(X_va)
            probs = 1.0 / (1.0 + np.exp(-dfunc))
        else:
            _, probs = clf.predict(X_va)
            if hasattr(probs, "ndim") and probs.ndim == 2 and probs.shape[1] == 2:
                probs = probs[:, 1]

        fpr, tpr, _ = roc_curve(y_va, probs)
        from sklearn.metrics import auc
        roc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC = {roc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.7)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("Validation ROC Curves: Classical Baselines (4D Reduced Breast Cancer)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "classical_roc_curves.png", dpi=300)
    fig.savefig(FIGURES_DIR / "classical_roc_curves.svg")
    plt.close(fig)
    print(f"[Figure] Saved: {FIGURES_DIR / 'classical_roc_curves.png'}")


def generate_classical_decision_boundaries() -> None:
    """Plots 2D decision boundaries for Two Moons across classical models."""
    X, y, _ = load_raw_dataset("moons", seed=42)
    splits = prepare_stratified_splits(X, y, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
    X_tr, y_tr = splits["train"]
    X_va, y_va = splits["val"]

    # Train 4 key models
    m_lr = train_logistic_regression(X_tr, y_tr, random_state=42)
    m_svm = train_svm(X_tr, y_tr, {"C": 10.0, "gamma": 1.0})
    m_rf = train_random_forest(X_tr, y_tr, max_depth=5, random_state=42)
    m_dnn, _, _ = train_pytorch_dnn(X_tr, y_tr, X_va, y_va, input_dim=2, hidden_dims=(16, 8), epochs=80, seed=42)

    models_to_plot = [
        ("Logistic Regression (Linear)", m_lr, "lr"),
        ("SVM with RBF Kernel (Non-linear)", m_svm, "svm"),
        ("Random Forest (Ensemble Tree)", m_rf, "rf"),
        ("PyTorch Neural Network (MLP)", m_dnn, "dnn"),
    ]

    # Grid for contour
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 150), np.linspace(y_min, y_max, 150))
    grid_points = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.flatten()

    for idx, (title, model, mtype) in enumerate(models_to_plot):
        ax = axes[idx]
        if mtype == "dnn":
            preds, _ = predict_pytorch_dnn(model, grid_points)
        else:
            preds = model.predict(grid_points)

        Z = preds.reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
        ax.scatter(X_tr[y_tr == 0, 0], X_tr[y_tr == 0, 1], c="#1976D2", edgecolors="k", s=30, label="Train Class 0")
        ax.scatter(X_tr[y_tr == 1, 0], X_tr[y_tr == 1, 1], c="#D32F2F", edgecolors="k", s=30, label="Train Class 1")
        ax.scatter(X_va[:, 0], X_va[:, 1], c="gold", edgecolors="black", s=40, marker="^", label="Val Samples")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Decision Boundary Topologies: Classical Baselines on Two Moons", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "classical_decision_boundaries.png", dpi=300)
    fig.savefig(FIGURES_DIR / "classical_decision_boundaries.svg")
    plt.close(fig)
    print(f"[Figure] Saved: {FIGURES_DIR / 'classical_decision_boundaries.png'}")


def run_all_figure_generation() -> None:
    print("=" * 80)
    print("Generating Scientific Figures for Phase 4 EDA and Classical Baselines")
    print("=" * 80)
    generate_eda_class_distribution()
    generate_eda_pca_2d_projections()
    generate_eda_correlation_heatmaps()
    generate_eda_feature_boxplots()
    generate_classical_accuracy_and_f1_comparison()
    generate_classical_training_time_and_params()
    generate_classical_roc_curves()
    generate_classical_decision_boundaries()
    print("\n✅ All scientific figures generated and saved successfully.")


if __name__ == "__main__":
    run_all_figure_generation()
