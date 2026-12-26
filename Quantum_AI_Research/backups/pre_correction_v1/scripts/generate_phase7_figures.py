"""
scripts/generate_phase7_figures.py
==================================
Phase 7 — Publication Figures Generation (PNG + SVG + PDF)
Author: Tangella Nagaraju
Project: NA-ADR-HQNN Research

Generates 8 multi-format publication figures strictly from empirical CSV tables:
  1. fig_noise_resilience_curves        (Accuracy & F1 vs depolarizing noise rate p across depths)
  2. fig_pareto_frontiers              (Macro F1 vs CNOT count at varying noise intensities)
  3. fig_hyperparameter_sensitivity    (Objective score J vs penalty coefficients lambda_g, lambda_d, lambda_r)
  4. fig_training_inference_scenarios  (Accuracy across Scenarios A-D under environmental noise)
  5. fig_entanglement_noise_interaction(Performance degradation under linear, circular, none entanglement)
  6. fig_measurement_shot_convergence  (Accuracy vs finite shot counts [512, 1024, 4096, exact])
  7. fig_ablation_10_variants          (10-variant degradation breakdown under physical noise)
  8. fig_gradient_trainability         (Gradient norm variance vs depth and noise rate)

All figures saved in:
  - PNG (300 DPI)
  - SVG (vector format)
  - PDF (vector publication format)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGS_DIR = PROJECT_ROOT / "results" / "figures"
FIGS_DIR.mkdir(parents=True, exist_ok=True)

# Publication style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "lines.linewidth": 1.75,
    "lines.markersize": 5,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save figure in PNG (300 DPI), SVG, and PDF formats."""
    for ext in ["png", "svg", "pdf"]:
        out_path = FIGS_DIR / f"{name}.{ext}"
        if ext == "png":
            fig.savefig(out_path, dpi=300, bbox_inches="tight")
        else:
            fig.savefig(out_path, bbox_inches="tight")
    print(f"  [Figure] Saved {name} (PNG, SVG, PDF)")


# ===========================================================================
# 1. Noise Resilience Curves
# ===========================================================================

def plot_noise_resilience() -> None:
    csv_path = TABLES_DIR / "noise_robustness_results.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    df_bc = df[df["dataset"] == "breast_cancer"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)

    depth_colors = {1: "#2ca02c", 2: "#1f77b4", 4: "#ff7f0e", 6: "#d62728"}
    depth_markers = {1: "o", 2: "s", 4: "^", 6: "D"}

    for L in [1, 2, 4, 6]:
        sub = df_bc[df_bc["model"] == f"FixedDRQ_L{L}"]
        agg = sub.groupby("noise_rate").agg(
            acc_mean=("val_accuracy", "mean"),
            acc_std=("val_accuracy", "std"),
            f1_mean=("val_macro_f1", "mean"),
            f1_std=("val_macro_f1", "std"),
        ).reset_index()

        axes[0].plot(agg["noise_rate"], agg["acc_mean"], label=f"Fixed L={L}",
                     color=depth_colors[L], marker=depth_markers[L])
        axes[0].fill_between(agg["noise_rate"], agg["acc_mean"] - agg["acc_std"],
                             agg["acc_mean"] + agg["acc_std"], color=depth_colors[L], alpha=0.15)

        axes[1].plot(agg["noise_rate"], agg["f1_mean"], label=f"Fixed L={L}",
                     color=depth_colors[L], marker=depth_markers[L])
        axes[1].fill_between(agg["noise_rate"], agg["f1_mean"] - agg["f1_std"],
                             agg["f1_mean"] + agg["f1_std"], color=depth_colors[L], alpha=0.15)

    # Plot adaptive model
    sub_ad = df_bc[df_bc["model"] == "NoiseUnaware_Adaptive"]
    if not sub_ad.empty:
        agg_ad = sub_ad.groupby("noise_rate").agg(
            acc_mean=("val_accuracy", "mean"),
            f1_mean=("val_macro_f1", "mean"),
        ).reset_index()
        axes[0].plot(agg_ad["noise_rate"], agg_ad["acc_mean"], label="Adaptive (Unaware)",
                     color="#9467bd", linestyle="--", marker="x")
        axes[1].plot(agg_ad["noise_rate"], agg_ad["f1_mean"], label="Adaptive (Unaware)",
                     color="#9467bd", linestyle="--", marker="x")

    axes[0].set_title("(a) Validation Accuracy vs. Noise Rate")
    axes[0].set_xlabel("Depolarizing Noise Rate $p$")
    axes[0].set_ylabel("Validation Accuracy")
    axes[0].grid(True)
    axes[0].legend(loc="lower left")

    axes[1].set_title("(b) Macro F1-Score vs. Noise Rate")
    axes[1].set_xlabel("Depolarizing Noise Rate $p$")
    axes[1].set_ylabel("Macro F1-Score")
    axes[1].grid(True)
    axes[1].legend(loc="lower left")

    plt.tight_layout()
    save_figure(fig, "fig1_noise_resilience_curves")
    plt.close(fig)


# ===========================================================================
# 2. Pareto Frontier
# ===========================================================================

def plot_pareto_frontiers() -> None:
    csv_path = TABLES_DIR / "pareto_frontier_results.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    noise_palette = {0.0: "#1f77b4", 0.005: "#2ca02c", 0.010: "#ff7f0e", 0.020: "#d62728", 0.050: "#9467bd"}

    for p, sub in df.groupby("noise_rate"):
        color = noise_palette.get(p, "gray")
        ax.scatter(sub["cnot_gates"], sub["val_macro_f1"], label=f"$p={p:.3f}$",
                   color=color, s=50, alpha=0.85)
        # Highlight Pareto efficient
        front = sub[sub["pareto_f1_vs_cnots"]].sort_values("cnot_gates")
        ax.plot(front["cnot_gates"], front["val_macro_f1"], color=color, linestyle="--", linewidth=1.2)

    ax.set_title("Pareto Frontier: Macro F1 vs. Two-Qubit CNOT Budget")
    ax.set_xlabel("Two-Qubit CNOT Gates ($G$)")
    ax.set_ylabel("Macro F1-Score")
    ax.grid(True)
    ax.legend(title="Depolarizing $p$", loc="lower right")

    plt.tight_layout()
    save_figure(fig, "fig2_pareto_f1_vs_cnots")
    plt.close(fig)


# ===========================================================================
# 3. Hyperparameter Sensitivity
# ===========================================================================

def plot_hyperparameter_sensitivity() -> None:
    csv_path = TABLES_DIR / "hyperparameter_sensitivity.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    params = ["lambda_g", "lambda_d", "lambda_r"]
    titles = [r"(a) Gate Penalty $\lambda_g$", r"(b) Depth Penalty $\lambda_d$", r"(c) Robustness Penalty $\lambda_r$"]

    for idx, (param, title) in enumerate(zip(params, titles, strict=False)):
        sub = df[df["sweep_parameter"] == param]
        for p, p_sub in sub.groupby("noise_rate"):
            axes[idx].plot(p_sub["sweep_value"], p_sub["multi_objective_score"],
                           marker="o", label=f"$p={p:.3f}$")
        axes[idx].set_title(title)
        axes[idx].set_xlabel(f"Penalty Coefficient {param}")
        axes[idx].grid(True)
        if idx == 0:
            axes[idx].set_ylabel("Multi-Objective Score $J(\\theta, a)$")
        if idx == 2:
            axes[idx].legend(loc="upper left")

    plt.tight_layout()
    save_figure(fig, "fig3_hyperparameter_sensitivity")
    plt.close(fig)


# ===========================================================================
# 4. Training/Inference Noise Scenarios
# ===========================================================================

def plot_noise_scenarios() -> None:
    csv_path = TABLES_DIR / "noise_scenario_results.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    agg = df.groupby(["scenario_name", "infer_noise"]).agg(
        acc_mean=("val_accuracy", "mean"),
        acc_std=("val_accuracy", "std"),
    ).reset_index()

    scenario_styles = {
        "Noiseless+Noiseless": ("#2ca02c", "-.", "o"),
        "NoiselessTrain+NoisyInfer": ("#d62728", ":", "s"),
        "NoiseAwareTrain+MatchingInfer": ("#1f77b4", "-", "^"),
        "NoiseAwareTrain+UnseenInfer": ("#ff7f0e", "--", "D"),
    }

    for sc_name, sub in agg.groupby("scenario_name"):
        color, ls, marker = scenario_styles.get(sc_name, ("black", "-", "x"))
        ax.plot(sub["infer_noise"], sub["acc_mean"], label=sc_name,
                color=color, linestyle=ls, marker=marker)
        ax.fill_between(sub["infer_noise"], sub["acc_mean"] - sub["acc_std"],
                        sub["acc_mean"] + sub["acc_std"], color=color, alpha=0.12)

    ax.set_title("Training & Inference Noise Scenarios (A–D)")
    ax.set_xlabel("Inference Depolarizing Noise Rate $p$")
    ax.set_ylabel("Validation Accuracy")
    ax.grid(True)
    ax.legend(loc="lower left")

    plt.tight_layout()
    save_figure(fig, "fig4_training_inference_scenarios")
    plt.close(fig)


# ===========================================================================
# 5. Entanglement × Noise Interaction
# ===========================================================================

def plot_entanglement_noise() -> None:
    csv_path = TABLES_DIR / "entanglement_noise_results.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    agg = df.groupby(["entanglement", "noise_rate"]).agg(
        acc_mean=("val_accuracy", "mean"),
        acc_std=("val_accuracy", "std"),
        f1_mean=("val_macro_f1", "mean"),
        f1_std=("val_macro_f1", "std"),
    ).reset_index()

    ent_styles = {
        "none": ("#7f7f7f", ":", "o", "None (No CNOTs)"),
        "linear": ("#1f77b4", "-", "s", "Linear (Chain)"),
        "circular": ("#d62728", "--", "^", "Circular (Ring)"),
    }

    for ent, sub in agg.groupby("entanglement"):
        color, ls, marker, label = ent_styles.get(ent, ("black", "-", "x", ent))
        axes[0].plot(sub["noise_rate"], sub["acc_mean"], label=label,
                     color=color, linestyle=ls, marker=marker)
        axes[0].fill_between(sub["noise_rate"], sub["acc_mean"] - sub["acc_std"],
                             sub["acc_mean"] + sub["acc_std"], color=color, alpha=0.15)

        axes[1].plot(sub["noise_rate"], sub["f1_mean"], label=label,
                     color=color, linestyle=ls, marker=marker)
        axes[1].fill_between(sub["noise_rate"], sub["f1_mean"] - sub["f1_std"],
                             sub["f1_mean"] + sub["f1_std"], color=color, alpha=0.15)

    axes[0].set_title("(a) Accuracy vs. Entanglement Topology")
    axes[0].set_xlabel("Noise Rate $p$")
    axes[0].set_ylabel("Validation Accuracy")
    axes[0].grid(True)
    axes[0].legend(loc="lower left")

    axes[1].set_title("(b) Macro F1 vs. Entanglement Topology")
    axes[1].set_xlabel("Noise Rate $p$")
    axes[1].set_ylabel("Macro F1-Score")
    axes[1].grid(True)
    axes[1].legend(loc="lower left")

    plt.tight_layout()
    save_figure(fig, "fig5_entanglement_noise_interaction")
    plt.close(fig)


# ===========================================================================
# 6. Measurement Shot Convergence
# ===========================================================================

def plot_shot_convergence() -> None:
    csv_path = TABLES_DIR / "shot_experiment_results.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    df_bc = df[df["dataset"] == "breast_cancer"]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    # Map shots to x-axis
    shot_map = {"512": 512, "1024": 1024, "4096": 4096, "exact": 8192}
    df_bc["shots_numeric"] = df_bc["shots"].astype(str).map(shot_map)

    for p, sub in df_bc.groupby("noise_rate"):
        agg = sub.groupby("shots_numeric").agg(
            acc_mean=("val_accuracy", "mean"),
            acc_std=("val_accuracy", "std"),
        ).reset_index()
        ax.plot(agg["shots_numeric"], agg["acc_mean"], marker="o", label=f"$p={p:.3f}$")

    ax.set_xscale("log")
    ax.set_xticks([512, 1024, 4096, 8192])
    ax.set_xticklabels(["512", "1024", "4096", "Exact"])
    ax.set_title("Validation Accuracy vs. Finite Measurement Shots")
    ax.set_xlabel("Measurement Shots (Analytic = Exact)")
    ax.set_ylabel("Validation Accuracy")
    ax.grid(True, which="both")
    ax.legend(title="Depolarizing $p$", loc="lower right")

    plt.tight_layout()
    save_figure(fig, "fig6_measurement_shot_convergence")
    plt.close(fig)


# ===========================================================================
# 7. 10-Variant Ablation Suite
# ===========================================================================

def plot_10_variant_ablations() -> None:
    csv_path = TABLES_DIR / "phase7_ablation_results.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(10, 5))
    agg = df.groupby(["variant", "noise_rate"]).agg(
        f1_mean=("val_macro_f1", "mean")
    ).reset_index()

    p_values = [0.0, 0.005, 0.010, 0.020]
    x = np.arange(len(df["variant"].unique()))
    width = 0.2

    variants = sorted(df["variant"].unique())
    clean_labels = [v.replace("V", "").replace("_", " ") for v in variants]

    for i, p in enumerate(p_values):
        sub = agg[agg["noise_rate"] == p].set_index("variant")
        vals = [sub.loc[v]["f1_mean"] if v in sub.index else 0.0 for v in variants]
        ax.bar(x + i * width, vals, width, label=f"$p={p:.3f}$", alpha=0.85)

    ax.set_title("Systematic 10-Variant Ablation Suite across Noise Intensities")
    ax.set_ylabel("Validation Macro F1-Score")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(clean_labels, rotation=35, ha="right", fontsize=8.5)
    ax.grid(True, axis="y")
    ax.legend(title="Noise Rate $p$", loc="lower left")

    plt.tight_layout()
    save_figure(fig, "fig7_ablation_10_variants")
    plt.close(fig)


# ===========================================================================
# 8. Gradient Trainability Analysis
# ===========================================================================

def plot_gradient_trainability() -> None:
    csv_path = TABLES_DIR / "gradient_trainability_results.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))

    depth_colors = {1: "#2ca02c", 2: "#1f77b4", 4: "#ff7f0e", 6: "#d62728"}

    for L in [1, 2, 4, 6]:
        sub = df[df["depth_layers"] == L]
        axes[0].plot(sub["noise_rate"], sub["mean_grad_norm"],
                     marker="o", label=f"$L={L}$", color=depth_colors[L])
        axes[1].plot(sub["noise_rate"], sub["var_grad_norm"],
                     marker="s", label=f"$L={L}$", color=depth_colors[L])

    axes[0].set_title("(a) Mean Gradient Norm vs. Noise Rate")
    axes[0].set_xlabel("Depolarizing Noise Rate $p$")
    axes[0].set_ylabel(r"$\|\nabla_\theta \mathcal{L}\|_2$")
    axes[0].grid(True)
    axes[0].legend(loc="upper right")

    axes[1].set_title("(b) Gradient Variance vs. Noise Rate (Barren Plateau Mitigation)")
    axes[1].set_xlabel("Depolarizing Noise Rate $p$")
    axes[1].set_ylabel(r"$\mathrm{Var}(\|\nabla_\theta \mathcal{L}\|_2)$")
    axes[1].grid(True)
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    save_figure(fig, "fig8_gradient_trainability")
    plt.close(fig)


# ===========================================================================
# Main
# ===========================================================================

def main():
    print("=" * 70)
    print("GENERATING PHASE 7 MULTI-FORMAT PUBLICATION FIGURES (PNG + SVG + PDF)")
    print("=" * 70)

    plot_noise_resilience()
    plot_pareto_frontiers()
    plot_hyperparameter_sensitivity()
    plot_noise_scenarios()
    plot_entanglement_noise()
    plot_shot_convergence()
    plot_10_variant_ablations()
    plot_gradient_trainability()

    print("\n[DONE] All Phase 7 publication figures generated successfully.\n")


if __name__ == "__main__":
    main()
