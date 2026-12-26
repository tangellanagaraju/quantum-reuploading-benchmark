"""
scripts/run_classical_baselines.py
==================================
Phase 4 Classical Machine Learning Benchmarking & Dataset Profiling
Author: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

Executes:
1. Dataset acquisition and integrity profiling across all 6 benchmark datasets.
2. Full vs. Quantum-Compatible (4-dim PCA scaled to [0, pi]) feature extraction.
3. 5-seed pilot benchmarking on Breast Cancer Wisconsin and Two Moons across 7 classical baselines:
   - Logistic Regression (L2)
   - Support Vector Machine (RBF kernel, Optuna-tuned)
   - Random Forest (100 estimators)
   - Gradient Boosting (100 estimators)
   - Classical Multilayer Perceptron (Standard MLP)
   - Random Fourier Features (RFF)
   - Parameter-Matched Classical Neural Network (PyTorch / MLP with ~37 params)
4. Logs metrics: Accuracy, Balanced Accuracy, Precision, Recall, Macro F1, ROC-AUC, MCC,
   train time, inference time, parameter count.
5. Saves results/tables/dataset_summary.csv, results/tables/classical_baseline_results.csv,
   and results/raw/classical_experiment_logs.json.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classical_models import (  # noqa: E402
    build_classical_mlp,
    count_gradient_boosting_nodes,
    count_logistic_regression_params,
    count_parameters,
    count_random_forest_nodes,
    count_rff_params,
    count_svm_params,
    predict_mlp,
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
    inspect_dataset_integrity,
    load_raw_dataset,
    prepare_stratified_splits,
    preprocess_features,
)
from src.evaluation import evaluate_classification_predictions  # noqa: E402

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
RAW_DIR = PROJECT_ROOT / "results" / "raw"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2024, 2025, 2026]
PILOT_DATASETS = ["breast_cancer", "moons"]
ALL_DATASETS = ["breast_cancer", "moons", "circles", "iris", "wine", "sonar"]


def run_dataset_profiling() -> list[dict[str, str | int | float]]:
    """Generates dataset summary profiling table across all 6 datasets."""
    print("=" * 80)
    print("Profiling All 6 Benchmark Datasets")
    print("=" * 80)

    summary_rows = []

    for dname in ALL_DATASETS:
        meta = DATASET_METADATA[dname]
        X, y, feature_names = load_raw_dataset(dname)
        integrity = inspect_dataset_integrity(X, y)

        row = {
            "dataset_key": dname,
            "dataset_name": meta["name"],
            "source": meta["source"],
            "license": meta["license"],
            "n_samples": integrity["n_samples"],
            "n_raw_features": integrity["n_features"],
            "n_classes": meta["n_classes"],
            "class_distribution": str(integrity["class_distribution"]),
            "balance_ratio": integrity["balance_ratio"],
            "n_missing_values": integrity["n_missing"],
            "n_duplicate_rows": integrity["n_duplicates"],
            "feature_types": meta["feature_types"],
            "qml_relevance": meta["qml_relevance"],
            "limitations": meta["limitations"],
        }
        summary_rows.append(row)
        print(
            f"  {meta['name']:<40} | N={integrity['n_samples']:<4} | D={integrity['n_features']:<3} | "
            f"Missing={integrity['n_missing']} | Balance={integrity['balance_ratio']:.2f}"
        )

    # Save to CSV
    csv_path = TABLES_DIR / "dataset_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\n[Artifact] Saved dataset summary to: {csv_path}\n")

    return summary_rows


def train_and_eval_classical_model(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
) -> dict[str, float | int]:
    """Trains a specific classical model and evaluates on validation split."""
    input_dim = X_tr.shape[1]

    if model_name == "Logistic Regression":
        t0 = time.perf_counter()
        clf = train_logistic_regression(X_tr, y_tr, C=1.0, random_state=seed)
        t_train = time.perf_counter() - t0
        t0 = time.perf_counter()
        preds = clf.predict(X_va)
        probs = clf.predict_proba(X_va)
        t_infer = time.perf_counter() - t0
        n_params = count_logistic_regression_params(clf)

    elif model_name == "SVM (RBF Kernel)":
        t0 = time.perf_counter()
        tuned = tune_svm(X_tr, y_tr, n_trials=10)
        clf = train_svm(X_tr, y_tr, tuned["best_params"])
        t_train = time.perf_counter() - t0
        t0 = time.perf_counter()
        preds = clf.predict(X_va)
        # Decision function for ROC-AUC
        dfunc = clf.decision_function(X_va)
        probs = 1.0 / (1.0 + np.exp(-dfunc))
        t_infer = time.perf_counter() - t0
        n_params = count_svm_params(clf, input_dim)

    elif model_name == "Random Forest":
        t0 = time.perf_counter()
        clf = train_random_forest(X_tr, y_tr, n_estimators=100, max_depth=5, random_state=seed)
        t_train = time.perf_counter() - t0
        t0 = time.perf_counter()
        preds = clf.predict(X_va)
        probs = clf.predict_proba(X_va)
        t_infer = time.perf_counter() - t0
        n_params = count_random_forest_nodes(clf)

    elif model_name == "Gradient Boosting":
        t0 = time.perf_counter()
        clf = train_gradient_boosting(X_tr, y_tr, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=seed)
        t_train = time.perf_counter() - t0
        t0 = time.perf_counter()
        preds = clf.predict(X_va)
        probs = clf.predict_proba(X_va)
        t_infer = time.perf_counter() - t0
        n_params = count_gradient_boosting_nodes(clf)

    elif model_name == "Standard MLP":
        t0 = time.perf_counter()
        clf = build_classical_mlp(input_dim=input_dim, hidden_layer_sizes=(16, 8), random_state=seed)
        clf = train_mlp(clf, X_tr, y_tr)
        t_train = time.perf_counter() - t0
        t0 = time.perf_counter()
        preds = predict_mlp(clf, X_va)
        probs = clf.predict_proba(X_va)
        t_infer = time.perf_counter() - t0
        n_params = count_parameters(clf)

    elif model_name == "Random Fourier Features (RFF)":
        t0 = time.perf_counter()
        rff_model = train_rff(X_tr, y_tr, n_components=64, gamma=0.5, alpha=1.0)
        t_train = time.perf_counter() - t0
        t0 = time.perf_counter()
        preds = rff_model.predict(X_va)
        probs = rff_model.predict_proba(X_va)
        t_infer = time.perf_counter() - t0
        n_params = count_rff_params(rff_model)

    elif model_name == "Parameter-Matched NN":
        # Hidden dimension calibrated to match quantum parameter budget (~37 params)
        # Linear(input_dim, 4) -> 4*d + 4; Linear(4, 1) -> 4 + 1; Total = 5*d + 5
        hidden_dim = 4 if input_dim >= 4 else 6
        t0 = time.perf_counter()
        dnn, _hist, t_train = train_pytorch_dnn(
            X_tr, y_tr, X_va, y_va,
            input_dim=input_dim,
            hidden_dims=(hidden_dim,),
            epochs=80,
            seed=seed,
        )
        t0 = time.perf_counter()
        preds, probs = predict_pytorch_dnn(dnn, X_va)
        t_infer = time.perf_counter() - t0
        n_params = dnn.count_parameters()

    else:
        raise ValueError(f"Unknown model {model_name}")

    metrics = evaluate_classification_predictions(y_va, preds, probs)
    metrics["train_time_s"] = round(t_train, 4)
    metrics["infer_time_s"] = round(t_infer, 4)
    metrics["n_params"] = n_params
    return metrics


def execute_classical_benchmarks() -> list[dict[str, Any]]:
    """Runs the 5-seed pilot benchmarks across Breast Cancer and Two Moons."""
    print("=" * 80)
    print("Executing Classical Machine Learning Baselines (5 Random Seeds)")
    print("=" * 80)

    model_names = [
        "Logistic Regression",
        "SVM (RBF Kernel)",
        "Random Forest",
        "Gradient Boosting",
        "Standard MLP",
        "Random Fourier Features (RFF)",
        "Parameter-Matched NN",
    ]

    all_results: list[dict[str, Any]] = []

    for dname in PILOT_DATASETS:
        print(f"\n--- Benchmark Dataset: {dname.upper()} ---")
        X_raw, y_raw, _ = load_raw_dataset(dname)

        for seed in SEEDS:
            # 70 / 15 / 15 stratified split
            splits = prepare_stratified_splits(X_raw, y_raw, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=seed)
            processed = preprocess_features(splits, n_components=4, scale_to_quantum_angles=True)

            y_tr = processed["labels"]["train"]
            y_va = processed["labels"]["val"]

            for feature_mode in ["full", "reduced"]:
                X_tr = processed[feature_mode]["train"]
                X_va = processed[feature_mode]["val"]
                feat_dim = X_tr.shape[1]

                for mname in model_names:
                    eval_metrics = train_and_eval_classical_model(mname, X_tr, y_tr, X_va, y_va, seed=seed)

                    entry = {
                        "dataset": dname,
                        "feature_mode": feature_mode,
                        "feature_dim": feat_dim,
                        "model": mname,
                        "seed": seed,
                        **eval_metrics,
                    }
                    all_results.append(entry)

            print(f"  Completed seed {seed} across all models and feature modes.")

    # Save detailed CSV
    csv_path = TABLES_DIR / "classical_baseline_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\n[Artifact] Saved classical baseline results to: {csv_path}")

    # Save raw JSON logs
    json_path = RAW_DIR / "classical_experiment_logs.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"[Artifact] Saved raw classical experiment logs to: {json_path}")

    # Print Summary Table (Mean ± Std over 5 seeds)
    print("\n" + "=" * 90)
    print(f"{'Dataset':<14} | {'Features':<7} | {'Model':<25} | {'Acc (Mean±Std)':<16} | {'BalAcc':<8} | {'F1':<8} | {'Params'}")
    print("=" * 90)

    for dname in PILOT_DATASETS:
        for fmode in ["full", "reduced"]:
            for mname in model_names:
                sub = [r for r in all_results if r["dataset"] == dname and r["feature_mode"] == fmode and r["model"] == mname]
                accs = [r["accuracy"] for r in sub]
                bal_accs = [r["balanced_accuracy"] for r in sub]
                f1s = [r["f1_score"] for r in sub]
                pcount = sub[0]["n_params"]
                mean_acc, std_acc = np.mean(accs), np.std(accs)
                mean_bal = np.mean(bal_accs)
                mean_f1 = np.mean(f1s)
                print(
                    f"{dname:<14} | {fmode:<7} | {mname:<25} | {mean_acc:.4f} ± {std_acc:.4f} | "
                    f"{mean_bal:.4f}   | {mean_f1:.4f}   | {pcount}"
                )

    return all_results


if __name__ == "__main__":
    run_dataset_profiling()
    execute_classical_benchmarks()
