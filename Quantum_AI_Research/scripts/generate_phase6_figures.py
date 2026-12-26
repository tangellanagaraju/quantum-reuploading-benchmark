"""
scripts/generate_phase6_figures.py
==================================
Publication-Quality Figures for Phase 6: Proposed NA-ADR-HQNN Architecture
Author: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks

Generates 6 publication-ready figures (PNG 300 DPI + SVG):
1. phase6_system_architecture.png / .svg
2. phase6_controller_flowchart.png / .svg
3. phase6_selected_depth_vs_noise.png / .svg
4. phase6_performance_vs_noise.png / .svg
5. phase6_pareto_frontiers.png / .svg
6. phase6_ablation_comparison.png / .svg
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Publication styling
plt.rcParams.update({
    "font.sans-serif": "DejaVu Sans",
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "figure.autolayout": True,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

CLR_PRIMARY = "#1f77b4"     # Blue (NA-ADR-HQNN)
CLR_ORANGE = "#ff7f0e"      # Orange (Fixed-L4)
CLR_GREEN = "#2ca02c"       # Green (Fixed-L1)
CLR_RED = "#d62728"         # Red (VQC)
CLR_PURPLE = "#9467bd"      # Purple (Classical MLP / SVM)
CLR_GREY = "#7f7f7f"


def fig1_system_architecture():
    """Figure 1: Schematic of the Proposed NA-ADR-HQNN System Architecture."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")

    # Draw boxes
    def draw_box(x, y, w, h, title, subtitle, color, text_color="white"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.03,rounding_size=0.03",
            facecolor=color, edgecolor="#333333", linewidth=1.5
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=11, fontweight="bold", color=text_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=8.5, color=text_color, style="italic")

    # 1. Classical Input
    draw_box(0.02, 0.55, 0.18, 0.35, "Classical Input x", "n_dim Features\nx in [0, pi]^n", "#34495e")

    # 2. Hardware Noise Monitor
    draw_box(0.02, 0.08, 0.18, 0.35, "Noise Monitor", "Physical Error Rate p\nKraus Depolarizing", "#7f8c8d")

    # 3. Discrete Controller
    draw_box(0.28, 0.08, 0.24, 0.35, "Discrete Controller", "min J(c; p)\nBudget Filtering + Pareto", "#8e44ad")

    # 4. Adaptive Parameter Matrix
    draw_box(0.28, 0.55, 0.24, 0.35, "Adaptive Configuration", "Optimal L*(p), E*(p)\nAngle Contraction alpha(p)", "#2980b9")

    # 5. Hybrid QNN Block
    draw_box(0.59, 0.30, 0.23, 0.55, "Data Re-Uploading QNN", "Repeated Encoding\nU(x, theta_l) across L layers\nEnsemble Pauli-Z readout", "#16a085")

    # 6. Classical Post-Processing / Loss
    draw_box(0.87, 0.30, 0.11, 0.55, "Decision\n& Loss", "Sigmoid\nBinary CE\nAdam Opt", "#c0392b")

    # Draw arrows
    def draw_arrow(x1, y1, x2, y2, label=""):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(facecolor="#2c3e50", edgecolor="#2c3e50", width=1.5, headwidth=7)
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.04, label, ha="center", fontsize=8.5, fontweight="bold")

    draw_arrow(0.20, 0.725, 0.28, 0.725, "x")
    draw_arrow(0.20, 0.255, 0.28, 0.255, "Error rate p")
    draw_arrow(0.40, 0.43, 0.40, 0.55, "Config (L, E, alpha)")
    draw_arrow(0.52, 0.725, 0.59, 0.65, "Param Setup")
    draw_arrow(0.82, 0.575, 0.87, 0.575, "Tr(rho Z)")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Proposed Noise-Aware Adaptive Data Re-Uploading Hybrid Quantum Architecture (NA-ADR-HQNN)",
                 fontsize=12, fontweight="bold", pad=15)

    for ext in ["png", "svg"]:
        plt.savefig(FIGURES_DIR / f"phase6_system_architecture.{ext}")
    plt.close()
    print("  [Fig 1] Saved phase6_system_architecture")


def fig2_controller_flowchart():
    """Figure 2: Multi-Objective Discrete Decision Flowchart."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axis("off")

    def draw_step(x, y, w, h, text, color, shape="rect"):
        if shape == "diamond":
            diamond = patches.Polygon([
                [x + w / 2, y], [x + w, y + h / 2],
                [x + w / 2, y + h], [x, y + h / 2]
            ], facecolor=color, edgecolor="#222222", linewidth=1.2)
            ax.add_patch(diamond)
        else:
            rect = patches.FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.02",
                facecolor=color, edgecolor="#222222", linewidth=1.2
            )
            ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="white")

    # Step 1: Input Noise
    draw_step(0.03, 0.4, 0.16, 0.2, "Estimate Noise\nRate p in [0, 1]", "#34495e")

    # Step 2: Generate Candidates
    draw_step(0.23, 0.4, 0.17, 0.2, "Generate Set C\nL in {1..4}\nE in {none, lin, circ}", "#2980b9")

    # Step 3: Hard Budget Filter
    draw_step(0.44, 0.35, 0.18, 0.3, "Filter via Budget:\nD <= D_max\nG <= G_max\nP <= P_max", "#e67e22", shape="diamond")

    # Step 4: Multi-Objective Evaluation
    draw_step(0.66, 0.4, 0.16, 0.2, "Compute J(c; p)\nLoss + Pen_G + Pen_D\n+ Pen_R(p)", "#8e44ad")

    # Step 5: Optimal Selection
    draw_step(0.85, 0.4, 0.13, 0.2, "Select c*\nTie-Break:\nMin CNOTs", "#27ae60")

    def draw_arr(x1, y1, x2, y2, text=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(facecolor="#333", edgecolor="#333", width=1.2, headwidth=6))
        if text:
            ax.text((x1 + x2) / 2, y1 + 0.05, text, ha="center", fontsize=8, fontweight="bold")

    draw_arr(0.19, 0.5, 0.23, 0.5)
    draw_arr(0.40, 0.5, 0.44, 0.5)
    draw_arr(0.62, 0.5, 0.66, 0.5, "Feasible")
    draw_arr(0.82, 0.5, 0.85, 0.5)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Discrete Resource-Constrained Noise-Aware Optimization Flowchart",
                 fontsize=12, fontweight="bold", pad=15)

    for ext in ["png", "svg"]:
        plt.savefig(FIGURES_DIR / f"phase6_controller_flowchart.{ext}")
    plt.close()
    print("  [Fig 2] Saved phase6_controller_flowchart")


def fig3_selected_depth_vs_noise():
    """Figure 3: Selected Circuit Depth vs Physical Depolarizing Noise Rate."""
    sel_path = TABLES_DIR / "architecture_selection_results.csv"
    if not sel_path.exists():
        print("  [Skip Fig 3] architecture_selection_results.csv not found")
        return

    df = pd.read_csv(sel_path)
    fig, ax = plt.subplots(figsize=(7, 4.5))

    datasets = df["dataset"].unique()
    markers = ["o", "s", "^"]
    colors = [CLR_PRIMARY, CLR_ORANGE, CLR_GREEN]

    for dname, marker, color in zip(datasets, markers, colors, strict=False):
        sub = df[df["dataset"] == dname]
        mean_depth = sub.groupby("noise_rate")["selected_depth"].mean()
        std_depth = sub.groupby("noise_rate")["selected_depth"].std().fillna(0)
        p_vals = mean_depth.index.values

        ax.plot(p_vals, mean_depth.values, marker=marker, color=color, linewidth=2,
                label=f"{dname.replace('_', ' ').title()}")
        ax.fill_between(p_vals, mean_depth.values - std_depth.values,
                        mean_depth.values + std_depth.values, color=color, alpha=0.15)

    ax.set_xlabel("Physical Depolarizing Noise Rate p")
    ax.set_ylabel("Selected Circuit Depth L*(p)")
    ax.set_title("Adaptive Depth Contraction vs Physical Noise Rate", fontweight="bold")
    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(["L=1 (Minimal)", "L=2 (Shallow)", "L=3 (Moderate)", "L=4 (Full Capacity)"])
    ax.legend(frameon=True, loc="upper right")

    for ext in ["png", "svg"]:
        plt.savefig(FIGURES_DIR / f"phase6_selected_depth_vs_noise.{ext}")
    plt.close()
    print("  [Fig 3] Saved phase6_selected_depth_vs_noise")


def fig4_performance_vs_noise():
    """Figure 4: Out-of-Sample Accuracy under Depolarizing Noise Sweep."""
    res_path = TABLES_DIR / "adaptive_pilot_results.csv"
    if not res_path.exists():
        print("  [Skip Fig 4] adaptive_pilot_results.csv not found")
        return

    df = pd.read_csv(res_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    datasets = ["breast_cancer", "moons"]
    model_styles = {
        "NA-ADR-HQNN (Adaptive)": (CLR_PRIMARY, "o", "-", 2.5),
        "Fixed-Depth DRQ (L=4)": (CLR_ORANGE, "s", "--", 1.8),
        "Fixed-Depth DRQ (L=1)": (CLR_GREEN, "^", ":", 1.8),
        "Standard VQC (L=2)": (CLR_RED, "x", "-.", 1.5),
        "Parameter-Matched MLP": (CLR_PURPLE, "D", "--", 1.5),
    }

    for idx, dname in enumerate(datasets):
        ax = axes[idx]
        sub = df[df["dataset"] == dname]

        for mname, (color, marker, ls, lw) in model_styles.items():
            msub = sub[sub["model_name"] == mname]
            if len(msub) == 0:
                continue

            grp = msub.groupby("noise_rate")["accuracy"].agg(["mean", "std"]).reset_index()
            # If classical, replicate across noise rates for visual baseline comparison
            if mname == "Parameter-Matched MLP" and len(grp) == 1:
                m_val = grp["mean"].values[0]
                ax.axhline(m_val, color=color, linestyle=ls, linewidth=lw,
                           label=f"{mname} (Classical Ref)")
                continue

            ax.plot(grp["noise_rate"], grp["mean"], label=mname, color=color,
                    marker=marker, linestyle=ls, linewidth=lw)
            ax.fill_between(grp["noise_rate"], grp["mean"] - grp["std"],
                            grp["mean"] + grp["std"], color=color, alpha=0.15)

        ax.set_title(f"Dataset: {dname.replace('_', ' ').title()}", fontweight="bold")
        ax.set_xlabel("Depolarizing Noise Rate p")
        if idx == 0:
            ax.set_ylabel("Validation Accuracy")
        ax.legend(frameon=True, fontsize=8, loc="lower left")

    plt.suptitle("Model Performance Resilience under Noise Sweep: Adaptive vs Static Baselines",
                 fontweight="bold", fontsize=12)

    for ext in ["png", "svg"]:
        plt.savefig(FIGURES_DIR / f"phase6_performance_vs_noise.{ext}")
    plt.close()
    print("  [Fig 4] Saved phase6_performance_vs_noise")


def fig5_pareto_frontiers():
    """Figure 5: Pareto Accuracy vs 2-Qubit CNOT Gate Count."""
    res_path = TABLES_DIR / "adaptive_pilot_results.csv"
    if not res_path.exists():
        print("  [Skip Fig 5] adaptive_pilot_results.csv not found")
        return

    df = pd.read_csv(res_path)
    fig, ax = plt.subplots(figsize=(7, 5))

    # Evaluate at moderate noise p=0.010
    sub = df[(df["noise_rate"] == 0.010) & (df["dataset"] == "breast_cancer")]
    if len(sub) == 0:
        sub = df[df["dataset"] == "breast_cancer"]

    grp = sub.groupby("model_name").agg({
        "accuracy": "mean",
        "cnot_gates": "mean",
        "total_gates": "mean",
        "depth": "mean",
    }).reset_index()

    colors = [CLR_PRIMARY, CLR_ORANGE, CLR_GREEN, CLR_RED, CLR_PURPLE]
    for i, row in grp.iterrows():
        ax.scatter(row["cnot_gates"], row["accuracy"], s=130, color=colors[i % len(colors)],
                   edgecolors="black", linewidth=1.2, zorder=5)
        ax.annotate(row["model_name"], (row["cnot_gates"] + 0.3, row["accuracy"] + 0.01),
                    fontsize=8.5, fontweight="bold")

    ax.set_xlabel("Two-Qubit CNOT Gate Count")
    ax.set_ylabel("Accuracy under Noise (p=0.010)")
    ax.set_title("Resource-Accuracy Pareto Tradeoff (Breast Cancer)", fontweight="bold")

    for ext in ["png", "svg"]:
        plt.savefig(FIGURES_DIR / f"phase6_pareto_frontiers.{ext}")
    plt.close()
    print("  [Fig 5] Saved phase6_pareto_frontiers")


def fig6_ablation_comparison():
    """Figure 6: Preliminary Ablation Study Performance Comparison."""
    abl_path = TABLES_DIR / "preliminary_ablation_results.csv"
    if not abl_path.exists():
        print("  [Skip Fig 6] preliminary_ablation_results.csv not found")
        return

    df = pd.read_csv(abl_path)
    fig, ax = plt.subplots(figsize=(9, 4.8))

    variants = df["variant_name"].unique()
    bar_width = 0.35
    x = np.arange(len(variants))

    means_clean = []
    means_noisy = []

    for v in variants:
        v_df = df[df["variant_name"] == v]
        c_acc = v_df[v_df["noise_rate"] == 0.0]["accuracy"].mean()
        n_acc = v_df[v_df["noise_rate"] == 0.020]["accuracy"].mean()
        means_clean.append(c_acc)
        means_noisy.append(n_acc)

    ax.bar(x - bar_width / 2, means_clean, bar_width, label="Clean (p=0.0)",
           color=CLR_PRIMARY, edgecolor="black")
    ax.bar(x + bar_width / 2, means_noisy, bar_width, label="Noisy (p=0.020)",
           color=CLR_ORANGE, edgecolor="black")

    ax.set_ylabel("Validation Accuracy")
    ax.set_title("Ablation Study: Architecture Variant Resilience under Noise", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([v.replace("Ablation: ", "") for v in variants], rotation=20, ha="right", fontsize=8.5)
    ax.legend(frameon=True)
    ax.set_ylim(0.0, 1.05)

    for ext in ["png", "svg"]:
        plt.savefig(FIGURES_DIR / f"phase6_ablation_comparison.{ext}")
    plt.close()
    print("  [Fig 6] Saved phase6_ablation_comparison")


def main():
    print("=" * 80)
    print("GENERATING PHASE 6 PUBLICATION FIGURES (300 DPI PNG + SVG)")
    print("=" * 80)
    fig1_system_architecture()
    fig2_controller_flowchart()
    fig3_selected_depth_vs_noise()
    fig4_performance_vs_noise()
    fig5_pareto_frontiers()
    fig6_ablation_comparison()
    print("\nAll Phase 6 figures generated successfully!")


if __name__ == "__main__":
    main()
