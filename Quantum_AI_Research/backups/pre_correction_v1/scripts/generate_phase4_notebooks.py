"""
scripts/generate_phase4_notebooks.py
====================================
Generates and executes Phase 4 Jupyter Notebooks:
1. notebooks/dataset_analysis.ipynb
2. notebooks/classical_benchmarking.ipynb
Author: Tangella Nagaraju
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)


def create_dataset_analysis_notebook() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "language_info": {"name": "python", "version": "3.14.10"},
        "kernelspec": {"name": "python3", "display_name": "Python 3 (.venv)"},
    }

    cells = [
        nbf.v4.new_markdown_cell(
            "# Exploratory Data Analysis & Benchmark Dataset Profiling\n\n"
            "**Research Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks*\n"
            "**Author:** Tangella Nagaraju\n\n"
            "This notebook systematically loads, profiles, and visualizes all 6 benchmark datasets:\n"
            "1. Wisconsin Breast Cancer\n"
            "2. Synthetic Two Moons\n"
            "3. Synthetic Make Circles\n"
            "4. Fisher's Iris (Binarized)\n"
            "5. Wine Recognition (Binarized)\n"
            "6. Sonar (Mines vs. Rocks)"
        ),
        nbf.v4.new_code_cell(
            "import sys\n"
            "from pathlib import Path\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from src.datasets import DATASET_METADATA, load_raw_dataset, inspect_dataset_integrity\n"
            "print('Imports successful!')"
        ),
        nbf.v4.new_markdown_cell("## 1. Dataset Integrity & Summary Statistics"),
        nbf.v4.new_code_cell(
            "summary_data = []\n"
            "for dname, meta in DATASET_METADATA.items():\n"
            "    X, y, feature_names = load_raw_dataset(dname)\n"
            "    integ = inspect_dataset_integrity(X, y)\n"
            "    summary_data.append({\n"
            "        'Dataset': meta['name'].split('(')[0].strip(),\n"
            "        'Samples': integ['n_samples'],\n"
            "        'Features': integ['n_features'],\n"
            "        'Classes': meta['n_classes'],\n"
            "        'Missing': integ['n_missing'],\n"
            "        'Duplicates': integ['n_duplicates'],\n"
            "        'Balance Ratio': integ['balance_ratio']\n"
            "    })\n"
            "df_summary = pd.DataFrame(summary_data)\n"
            "df_summary"
        ),
        nbf.v4.new_markdown_cell("## 2. 2D PCA Projections & Class Separability"),
        nbf.v4.new_code_cell(
            "import matplotlib.pyplot as plt\n"
            "from sklearn.decomposition import PCA\n\n"
            "fig, axes = plt.subplots(2, 3, figsize=(14, 8))\n"
            "axes = axes.flatten()\n"
            "for idx, dname in enumerate(DATASET_METADATA.keys()):\n"
            "    ax = axes[idx]\n"
            "    X, y, _ = load_raw_dataset(dname)\n"
            "    if X.shape[1] > 2:\n"
            "        pca = PCA(n_components=2, random_state=42)\n"
            "        X_2d = pca.fit_transform(X)\n"
            "    else:\n"
            "        X_2d = X\n"
            "    ax.scatter(X_2d[y == 0, 0], X_2d[y == 0, 1], c='#1976D2', label='Class 0', alpha=0.7, edgecolors='k')\n"
            "    ax.scatter(X_2d[y == 1, 0], X_2d[y == 1, 1], c='#E53935', label='Class 1', alpha=0.7, edgecolors='k')\n"
            "    ax.set_title(DATASET_METADATA[dname]['name'].split('(')[0].strip(), fontsize=10)\n"
            "    ax.grid(True, alpha=0.25)\n"
            "    if idx == 0:\n"
            "        ax.legend(fontsize=8)\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell(r"## 3. Quantum-Compatible Angle Scaling (0 to $\pi$)"),
        nbf.v4.new_code_cell(
            "from src.datasets import prepare_stratified_splits, preprocess_features\n"
            "X, y, _ = load_raw_dataset('breast_cancer')\n"
            "splits = prepare_stratified_splits(X, y, seed=42)\n"
            "processed = preprocess_features(splits, n_components=4, scale_to_quantum_angles=True)\n"
            "X_tr_q = processed['reduced']['train']\n"
            "print('Quantum scaled training feature bounds:')\n"
            "print(f'Min: {X_tr_q.min():.4f}, Max: {X_tr_q.max():.4f} (Target: [0, {np.pi:.4f}])')\n"
            "print(f'Shape: {X_tr_q.shape}')"
        ),
    ]

    nb.cells = cells
    out_path = NOTEBOOKS_DIR / "dataset_analysis.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[Notebook] Created: {out_path}")


def create_classical_benchmarking_notebook() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "language_info": {"name": "python", "version": "3.14.10"},
        "kernelspec": {"name": "python3", "display_name": "Python 3 (.venv)"},
    }

    cells = [
        nbf.v4.new_markdown_cell(
            "# Classical Machine Learning Baselines & Benchmarking\n\n"
            "**Research Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks*\n"
            "**Author:** Tangella Nagaraju\n\n"
            "Evaluates 7 classical algorithms on Wisconsin Breast Cancer and Two Moons across full vs. quantum-reduced feature representations:\n"
            "1. Logistic Regression (L2)\n"
            "2. Support Vector Machine (RBF)\n"
            "3. Random Forest (100 Trees)\n"
            "4. Gradient Boosting (100 Trees)\n"
            "5. Standard Multilayer Perceptron (MLP)\n"
            "6. Random Fourier Features (RFF)\n"
            "7. Parameter-Matched Neural Network (~25-37 params)"
        ),
        nbf.v4.new_code_cell(
            "import sys\n"
            "from pathlib import Path\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "import pandas as pd\n"
            "results_csv = PROJECT_ROOT / 'results' / 'tables' / 'classical_baseline_results.csv'\n"
            "df = pd.read_csv(results_csv)\n"
            "print(f'Loaded {len(df)} experimental evaluation trials across 5 seeds!')\n"
            "df.head()"
        ),
        nbf.v4.new_markdown_cell("## 1. Summary Performance Table (Mean ± Std over 5 Seeds)"),
        nbf.v4.new_code_cell(
            "summary = df.groupby(['dataset', 'feature_mode', 'model'])[['accuracy', 'balanced_accuracy', 'f1_score', 'train_time_s', 'n_params']].agg(['mean', 'std']).round(4)\n"
            "summary"
        ),
        nbf.v4.new_markdown_cell("## 2. Accuracy Comparison: Full Features vs. 4-PCA Quantum-Reduced Features"),
        nbf.v4.new_code_cell(
            "import matplotlib.pyplot as plt\n"
            "bc_df = df[df['dataset'] == 'breast_cancer'].groupby(['feature_mode', 'model'])['accuracy'].mean().unstack(level=0)\n"
            "ax = bc_df.plot(kind='bar', figsize=(10, 5), color=['#2E7D32', '#1565C0'], rot=25)\n"
            "plt.title('Wisconsin Breast Cancer: Accuracy Comparison (Full 30D vs Quantum 4D)', fontsize=12, fontweight='bold')\n"
            "plt.ylabel('Validation Accuracy')\n"
            "plt.ylim(0.85, 1.0)\n"
            "plt.grid(True, alpha=0.3, axis='y')\n"
            "plt.legend(['Full Features (30D)', 'Quantum-Reduced (4D PCA)'], loc='lower right')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell("## 3. Decision Boundary Visualizations (Two Moons)"),
        nbf.v4.new_code_cell(
            "import matplotlib.image as mpimg\n"
            "fig_path = PROJECT_ROOT / 'results' / 'figures' / 'classical_decision_boundaries.png'\n"
            "if fig_path.exists():\n"
            "    img = mpimg.imread(fig_path)\n"
            "    plt.figure(figsize=(10, 8))\n"
            "    plt.imshow(img)\n"
            "    plt.axis('off')\n"
            "    plt.show()\n"
            "else:\n"
            "    print('Decision boundary figure not found.')"
        ),
    ]

    nb.cells = cells
    out_path = NOTEBOOKS_DIR / "classical_benchmarking.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[Notebook] Created: {out_path}")


if __name__ == "__main__":
    create_dataset_analysis_notebook()
    create_classical_benchmarking_notebook()
