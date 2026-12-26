"""
scripts/run_phase13c_analysis_tables_and_figures.py
====================================================
Phase 13C (Tasks 8, 10, 11) — Verified Statistical Analysis, 15 Publication Figures
(PDF, SVG, 300-DPI PNG), and 12 Verified CSV + LaTeX Publication Tables.
Reads strictly from verified `results_v3_1/` outputs and `CIRCUIT_RESOURCE_VERIFICATION.csv`.
Held-Out Test Split remains strictly LOCKED (zero test samples accessed even for plots).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import load_raw_dataset, prepare_stratified_splits, preprocess_features  # noqa: E402
from src.statistical_analysis import (  # noqa: E402
    adjust_p_values,
    cohens_dz,
    paired_bootstrap_ci,
    paired_t_test,
    rank_biserial_correlation,
    relative_reduction_pct,
    wilcoxon_test,
)

V3_1_DIR = PROJECT_ROOT / "results_v3_1"
FIG_DIR = V3_1_DIR / "figures"
TAB_DIR = V3_1_DIR / "tables"
STAT_DIR = V3_1_DIR / "statistics"
for _d in (FIG_DIR, TAB_DIR, STAT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _iqr(vals: np.ndarray) -> float:
    return float(np.percentile(vals, 75) - np.percentile(vals, 25)) if len(vals) > 0 else 0.0


def compute_all_statistics() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Task 8 descriptive stats, paired CIs, effect sizes, and multiplicity-adjusted tests."""
    dfp = pd.read_csv(V3_1_DIR / "full_policy_comparison_v3_1.csv")
    dfc = pd.read_csv(V3_1_DIR / "full_classical_baselines_v3_1.csv")

    # 1. Descriptive stats per (dataset, noise_rate, policy)
    desc_rows = []
    for (ds, p, pol), grp in dfp.groupby(["dataset", "noise_rate", "policy"]):
        f1s = grp["val_macro_f1"].to_numpy(dtype=float)
        bals = grp["val_balanced_accuracy"].to_numpy(dtype=float)
        cnots = grp["cnot_gates"].to_numpy(dtype=float)
        depths = grp["circuit_depth"].to_numpy(dtype=float)
        desc_rows.append({
            "dataset": ds,
            "independence_regime": "repeated_holdout_dependent" if ds == "breast_cancer" else "independent_synthetic_realizations",
            "noise_rate": float(p),
            "policy": pol,
            "selection_mode": grp["selection_mode"].iloc[0],
            "n_seeds": int(len(f1s)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s, ddof=1)),
            "f1_median": float(np.median(f1s)),
            "f1_iqr": _iqr(f1s),
            "bal_acc_mean": float(np.mean(bals)),
            "bal_acc_std": float(np.std(bals, ddof=1)),
            "mcc_mean": float(grp["val_mcc"].mean()),
            "roc_auc_mean": float(grp["val_roc_auc"].mean()),
            "val_loss_mean": float(grp["val_loss"].mean()),
            "cnot_mean": float(np.mean(cnots)),
            "cnot_median": float(np.median(cnots)),
            "cnot_iqr": _iqr(cnots),
            "depth_mean": float(np.mean(depths)),
        })
    desc_df = pd.DataFrame(desc_rows)
    desc_df.to_csv(STAT_DIR / "full_descriptive_stats_v3_1.csv", index=False)

    # Classical descriptive stats
    c_desc = (
        dfc.groupby(["dataset", "feature_space", "model"])
        .agg(
            n_seeds=("seed", "count"),
            trainable_parameters=("trainable_parameters", "first"),
            tuning_budget=("tuning_budget", "first"),
            f1_mean=("val_macro_f1", "mean"),
            f1_std=("val_macro_f1", "std"),
            f1_median=("val_macro_f1", "median"),
            bal_acc_mean=("val_balanced_accuracy", "mean"),
            mcc_mean=("val_mcc", "mean"),
            roc_auc_mean=("val_roc_auc", "mean"),
            train_time_mean_s=("train_time_s", "mean"),
            infer_time_mean_s=("infer_time_s", "mean"),
        )
        .reset_index()
    )
    c_desc.to_csv(STAT_DIR / "full_classical_summary_v3_1.csv", index=False)

    # 2. Paired comparison vs FixedDRQ_L4 (no pooling across noise rates)
    comp_policies = [
        "objective_adaptive",
        "estimated_noise_adaptive",
        "budget_constrained_val",
        "unconstrained_val_tuned",
        "noise_unaware",
        "rule_based",
        "global_best_fixed",
        "NonEntanglingDRQ_Best",
    ]
    stat_rows = []
    for ds in sorted(dfp["dataset"].unique()):
        indep = "repeated_holdout_dependent" if ds == "breast_cancer" else "independent_synthetic_realizations"
        for p in sorted(dfp["noise_rate"].unique()):
            sub_base = dfp[(dfp["dataset"] == ds) & (dfp["noise_rate"] == p) & (dfp["policy"] == "FixedDRQ_L4")].sort_values("seed")
            y_base = sub_base["val_macro_f1"].to_numpy(dtype=float)
            c_base = sub_base["cnot_gates"].to_numpy(dtype=float)
            for pol in comp_policies:
                sub_pol = dfp[(dfp["dataset"] == ds) & (dfp["noise_rate"] == p) & (dfp["policy"] == pol)].sort_values("seed")
                y_pol = sub_pol["val_macro_f1"].to_numpy(dtype=float)
                c_pol = sub_pol["cnot_gates"].to_numpy(dtype=float)
                ci_f1 = paired_bootstrap_ci(y_pol, y_base, statistic="mean", n_bootstraps=2000, seed=42)
                ci_cnot = paired_bootstrap_ci(c_base, c_pol, statistic="mean", n_bootstraps=2000, seed=42)
                w_res = wilcoxon_test(y_pol, y_base)
                t_res = paired_t_test(y_pol, y_base)
                diff = y_pol - y_base
                stat_rows.append({
                    "dataset": ds,
                    "independence_regime": indep,
                    "noise_rate": float(p),
                    "policy": pol,
                    "baseline": "FixedDRQ_L4",
                    "n_pairs": int(len(y_pol)),
                    "mean_f1_policy": float(np.mean(y_pol)),
                    "std_f1_policy": float(np.std(y_pol, ddof=1)),
                    "median_f1_policy": float(np.median(y_pol)),
                    "iqr_f1_policy": _iqr(y_pol),
                    "mean_f1_baseline": float(np.mean(y_base)),
                    "mean_f1_diff": float(np.mean(diff)),
                    "median_f1_diff": float(np.median(diff)),
                    "f1_diff_ci95_low": float(ci_f1["ci_lower"]),
                    "f1_diff_ci95_high": float(ci_f1["ci_upper"]),
                    "mean_cnot_policy": float(np.mean(c_pol)),
                    "mean_cnot_baseline": float(np.mean(c_base)),
                    "cnot_saved_mean": float(np.mean(c_base - c_pol)),
                    "cnot_saved_ci95_low": float(ci_cnot["ci_lower"]),
                    "cnot_saved_ci95_high": float(ci_cnot["ci_upper"]),
                    "cnot_reduction_pct": relative_reduction_pct(float(np.mean(c_base)), float(np.mean(c_pol))),
                    "cohens_dz": cohens_dz(y_pol, y_base),
                    "rank_biserial_r": rank_biserial_correlation(y_pol, y_base),
                    "wilcoxon_p_raw": float(w_res["p_value"]),
                    "paired_t_p_raw": float(t_res["p_value"]),
                })

    stat_df = pd.DataFrame(stat_rows)
    stat_df["wilcoxon_p_holm"] = np.nan
    stat_df["wilcoxon_p_fdr_bh"] = np.nan
    for (_, _), idx in stat_df.groupby(["dataset", "policy"]).groups.items():
        idxs = sorted(idx)
        raws = stat_df.loc[idxs, "wilcoxon_p_raw"].to_list()
        stat_df.loc[idxs, "wilcoxon_p_holm"] = adjust_p_values(raws, method="holm")
        stat_df.loc[idxs, "wilcoxon_p_fdr_bh"] = adjust_p_values(raws, method="fdr_bh")

    stat_df["statistical_inference_note"] = stat_df["independence_regime"].map({
        "repeated_holdout_dependent": "Split-resampling sensitivity only (repeated holdout correlation); non-significant p does not imply equivalence.",
        "independent_synthetic_realizations": "Independent synthetic seeds (n=10); non-significant p reflects limited power, not non-inferiority.",
    })
    stat_df.to_csv(STAT_DIR / "full_statistical_analysis_v3_1.csv", index=False)
    return desc_df, stat_df


def generate_conceptual_figures_01_to_04() -> None:
    """Draw Figures 01-04 programmatically in clean vector/300-DPI PNG formats."""
    # Figure 01: Overall System Architecture
    fig, ax = plt.subplots(figsize=(12.0, 4.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    boxes = [
        (0.3, 1.5, 2.0, 1.5, "#e8f1fa", "#1f77b4", "1. Data Ingestion &\nLeakage-Free Prep\n(Train-only Scaler/PCA\nScaled to [0, π])"),
        (2.7, 1.5, 2.2, 1.5, "#fff4e6", "#ff7f0e", "2. Candidate Pool\nClean Statevector\nTraining (12 Archs)\nL∈{1,2,4,6} × E"),
        (5.3, 1.5, 2.2, 1.5, "#edf7ed", "#2ca02c", "3. Noisy Mixed-State\nValidation & Offline\nBell Parity Audit\n(Kraus ρ Eval)"),
        (7.9, 1.5, 2.0, 1.5, "#f3e8ff", "#9467bd", "4. Noise-Aware\nController\nBudget Filter +\nMin J(a; p)"),
        (10.3, 1.5, 1.4, 1.5, "#fdeaea", "#d62728", "5. Selected\nNA-ADR-\nHQNN\n(p-Adapted)"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.5, fontweight="bold")
    for x1, x2 in [(2.4, 2.65), (5.0, 5.25), (7.6, 7.85), (10.0, 10.25)]:
        ax.annotate("", xy=(x2, 2.25), xytext=(x1, 2.25), arrowprops={"arrowstyle": "->", "lw": 1.8, "color": "#333333"})
    ax.text(6.0, 0.55, "Canonical Resource Accounting (v2.0-canonical-dag): Max Qubits ≤ 4 | ASAP DAG Depth ≤ 35 | CNOT ≤ 24 | Total Gates ≤ 100 | Params ≤ 80",
            ha="center", va="center", fontsize=8.5, bbox={"boxstyle": "round", "facecolor": "#f5f5f5", "edgecolor": "#bbbbbb"})
    ax.set_title("Figure 01: Overall NA-ADR-HQNN System Architecture (Clean Training + Validation Selection)", fontweight="bold", fontsize=11)
    _save_fig(fig, "fig01_overall_system_architecture")

    # Figure 02: Quantum Data Re-Uploading Circuit Schematic
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(-0.3, 4.3)
    ax.axis("off")
    for q in range(4):
        y = 3.2 - q * 0.85
        ax.plot([0.6, 10.7], [y, y], color="#222222", lw=1.2, zorder=1)
        ax.text(0.35, y, f"|0⟩ q{q}", ha="right", va="center", fontsize=9, fontweight="bold")
        for bx, lbl, col in [(1.2, "RX(αx+θ₀)", "#dbeafe"), (2.6, "RY(αx+θ₁)", "#dbeafe"), (4.0, "RZ(θ₂)", "#e0e7ff"),
                             (6.8, "RX(αx+θ'₀)", "#dbeafe"), (8.0, "RY(αx+θ'₁)", "#dbeafe"), (9.2, "RZ(θ'₂)", "#e0e7ff")]:
            rect = mpatches.FancyBboxPatch((bx, y - 0.25), 1.1, 0.5, boxstyle="round,pad=0.03", facecolor=col, edgecolor="#1f77b4", zorder=2)
            ax.add_patch(rect)
            ax.text(bx + 0.55, y, lbl, ha="center", va="center", fontsize=7.2)
        # Measurement box
        rect_m = mpatches.FancyBboxPatch((10.5, y - 0.22), 0.75, 0.44, boxstyle="round,pad=0.03", facecolor="#fee2e2", edgecolor="#dc2626", zorder=2)
        ax.add_patch(rect_m)
        ax.text(10.875, y, "⟨Zᵢ⟩", ha="center", va="center", fontsize=8, fontweight="bold")
    # Linear CNOT staircase in block 1 & block L
    for bx_c in [5.5, 10.1]:
        for q in range(3):
            y1 = 3.2 - q * 0.85
            y2 = 3.2 - (q + 1) * 0.85
            xc = bx_c + q * 0.25
            ax.plot([xc, xc], [y1, y2], color="#111111", lw=1.4, zorder=3)
            ax.scatter([xc], [y1], s=25, color="#111111", zorder=4)
            circ = mpatches.Circle((xc, y2), 0.11, facecolor="white", edgecolor="#111111", lw=1.4, zorder=4)
            ax.add_patch(circ)
            ax.plot([xc - 0.08, xc + 0.08], [y2, y2], color="#111111", lw=1.2, zorder=5)
            ax.plot([xc, xc], [y2 - 0.08, y2 + 0.08], color="#111111", lw=1.2, zorder=5)
    ax.text(3.35, 3.85, "Re-Uploading Block ℓ = 1", ha="center", fontsize=9, fontweight="bold", color="#1f77b4")
    ax.text(8.5, 3.85, "··· Block L (L ∈ {1,2,4,6})", ha="center", fontsize=9, fontweight="bold", color="#1f77b4")
    ax.text(6.0, 0.05, "Readout & BCE Classification:  η(x) = κ · ( Σᵢ w̃ᵢ ⟨Zᵢ⟩ + b ),   P(y=1|x) = σ(η(x))",
            ha="center", fontsize=8.8, bbox={"boxstyle": "round", "facecolor": "#fef2f2", "edgecolor": "#dc2626"})
    ax.set_title("Figure 02: Quantum Data Re-Uploading Parameterized Circuit & Multi-Qubit Ensemble Readout", fontweight="bold", fontsize=10.5)
    _save_fig(fig, "fig02_quantum_data_reuploading_circuit")

    # Figure 03: Entanglement Topology Comparison (none vs linear vs circular on 4 qubits)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    specs = [
        ("None (0 CNOT/block | 4q DAG Depth = 3L)", "none"),
        ("Linear (3 CNOT/block | 4q DAG Depth = 1+5L)", "linear"),
        ("Circular (4 CNOT/block | 4q DAG Depth = 7L)", "circular"),
    ]
    for ax, (title, ent) in zip(axes, specs, strict=False):
        ax.set_xlim(0, 4.6)
        ax.set_ylim(-0.3, 3.6)
        ax.axis("off")
        for q in range(4):
            y = 2.9 - q * 0.85
            ax.plot([0.4, 4.3], [y, y], color="#333333", lw=1.2)
            ax.text(0.32, y, f"q{q}", ha="right", va="center", fontsize=8.5, fontweight="bold")
            rect = mpatches.FancyBboxPatch((0.55, y - 0.22), 1.0, 0.44, boxstyle="round,pad=0.02", facecolor="#dbeafe", edgecolor="#1f77b4")
            ax.add_patch(rect)
            ax.text(1.05, y, "RX·RY·RZ", ha="center", va="center", fontsize=7.5)
        if ent in ("linear", "circular"):
            pairs = [(0, 1), (1, 2), (2, 3)] + ([(3, 0)] if ent == "circular" else [])
            for step, (c, t) in enumerate(pairs):
                xc = 2.0 + step * 0.55
                yc, yt = 2.9 - c * 0.85, 2.9 - t * 0.85
                ax.plot([xc, xc], [yc, yt], color="#dc2626" if (c == 3 and t == 0) else "#111111", lw=1.5)
                ax.scatter([xc], [yc], s=30, color="#dc2626" if (c == 3 and t == 0) else "#111111", zorder=4)
                ax.add_patch(mpatches.Circle((xc, yt), 0.11, facecolor="white", edgecolor="#dc2626" if (c == 3 and t == 0) else "#111111", lw=1.5, zorder=4))
        else:
            ax.text(2.8, 1.6, "No 2Q CNOTs\n(Noise Decoupled)", ha="center", va="center", fontsize=8.5, color="#555555", style="italic")
        ax.set_title(title, fontsize=8.5, fontweight="bold")
    fig.suptitle("Figure 03: Entanglement Topologies Inside One Re-Uploading Block (Verified Canonical Accounting)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig03_entanglement_topology_comparison")

    # Figure 04: Architecture-Selection Algorithm Flowchart
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    nodes = [
        (0.5, 3.8, 2.6, 0.9, "#e8f1fa", "#1f77b4", "Input Candidate Pool A (12 archs)\n+ ResourceBudget B\n(D≤35, G_2Q≤24, P≤80, n_q≤4)"),
        (3.8, 3.8, 2.5, 0.9, "#fef3c7", "#d97706", "Filter Feasible Subset A_feas\n(Excludes 4q L6_circular:\nDAG Depth = 42 > 35)"),
        (7.0, 3.8, 2.5, 0.9, "#edf7ed", "#15803d", "Retrieve Clean Loss L_val(a; 0)\n& Evaluate Kraus Noisy\nValidation Loss L_val(a; p)"),
        (2.0, 1.8, 2.7, 1.0, "#f3e8ff", "#7e22ce", "Compute Normalized Terms\nG_norm, D_norm & Relative Loss\nL_rob = |L_val(p)-L_val(0)| / (|L_val(0)|+ε)"),
        (5.6, 1.8, 3.3, 1.0, "#fee2e2", "#b91c1c", "Minimize Scalar Objective J(a; p):\nJ = L_val(p) + λ_g G_norm + λ_d D_norm + λ_r L_rob\nDeterministic Tie-Break → Selected a*(p)"),
    ]
    for x, y, w, h, fc, ec, txt in nodes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, lw=1.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8, fontweight="bold")
    for (x1, y1, x2, y2) in [(3.2, 4.25, 3.72, 4.25), (6.4, 4.25, 6.92, 4.25), (8.25, 3.72, 3.35, 2.88), (4.8, 2.3, 5.52, 2.3)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#222222"})
    ax.text(5.0, 0.65, "Comparators Evaluated on Same Pool: FixedDRQ_L1..L6 | NonEntangling | global_best_fixed | noise_unaware | rule_based | budget_constrained_val | unconstrained_val_tuned | estimated_noise_adaptive",
            ha="center", fontsize=7.6, bbox={"boxstyle": "round", "facecolor": "#f3f4f6", "edgecolor": "#9ca3af"})
    ax.set_title("Figure 04: Resource-Aware Multi-Objective Architecture Selection Algorithm (controller.py)", fontweight="bold", fontsize=10.5)
    _save_fig(fig, "fig04_architecture_selection_algorithm")


def generate_empirical_figures_05_to_15(stat_df: pd.DataFrame) -> None:
    """Generate Figures 05-15 strictly from verified v3.1 CSVs and train/val splits."""
    dfc = pd.read_csv(V3_1_DIR / "full_classical_baselines_v3_1.csv")
    dfp = pd.read_csv(V3_1_DIR / "full_policy_comparison_v3_1.csv")
    df_cand = pd.read_csv(V3_1_DIR / "full_candidate_results_v3_1.csv")
    df_ab = pd.read_csv(V3_1_DIR / "full_ablation_studies_v3_1.csv")
    df_nc = pd.read_csv(V3_1_DIR / "full_noise_channel_robustness_v3_1.csv")
    df_hw = pd.read_csv(V3_1_DIR / "full_hardware_inspired_v3_1.csv")
    datasets = ["breast_cancer", "moons", "circles"]

    # Figure 05: Dataset Distributions (Canonical Train+Val Only, seed=42)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    titles_05 = [
        ("breast_cancer", 4, "Breast Cancer PCA-2 Projection\n(N_train=341, N_val=114; Test Locked)"),
        ("moons", 2, "Synthetic Two Moons (Canonical N=200)\n(N_train=120, N_val=40; Test Locked)"),
        ("circles", 2, "Synthetic Circles (Canonical N=200)\n(N_train=120, N_val=40; Test Locked)"),
    ]
    for ax, (ds, nq, t_str) in zip(axes, titles_05, strict=False):
        Xr, yr, _ = load_raw_dataset(ds, seed=42)
        proc = preprocess_features(prepare_stratified_splits(Xr, yr, 0.60, 0.20, 0.20, seed=42), n_components=nq)
        X_tv = np.vstack([proc["reduced"]["train"], proc["reduced"]["val"]])
        y_tv = np.concatenate([proc["labels"]["train"], proc["labels"]["val"]])
        for cls_v, col, lbl in [(0, "#1f77b4", "Class 0"), (1, "#d62728", "Class 1")]:
            m = y_tv == cls_v
            ax.scatter(X_tv[m, 0], X_tv[m, 1], s=18, alpha=0.75, color=col, label=lbl)
        ax.set_title(t_str, fontsize=9)
        ax.set_xlabel("Encoded Feature 0 [0, π]")
        ax.set_ylabel("Encoded Feature 1 [0, π]")
        ax.legend(fontsize=7.5)
        ax.grid(True, alpha=0.25)
    fig.suptitle("Figure 05: Canonical Dataset Feature Distributions (Train + Validation Splits Only)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig05_dataset_distributions")

    # Figure 06: Classical vs Quantum Model Comparison (p=0.0, 10 seeds, Reduced Features)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))
    for ax, ds in zip(axes, datasets, strict=False):
        c_grp = dfc[(dfc["dataset"] == ds) & (dfc["feature_space"] == "Reduced_Features")].groupby("model")["val_macro_f1"]
        q_keep = ["FixedDRQ_L2", "FixedDRQ_L4", "FixedDRQ_L6", "NonEntanglingDRQ_Best", "objective_adaptive"]
        q_grp = dfp[(dfp["dataset"] == ds) & (dfp["noise_rate"] == 0.0) & (dfp["policy"].isin(q_keep))].groupby("policy")["val_macro_f1"]
        means = pd.concat([c_grp.mean(), q_grp.mean()])
        stds = pd.concat([c_grp.std(), q_grp.std()]).fillna(0.0)
        colors = ["#808080" if "Dummy" in m else ("#1f77b4" if m in c_grp.mean().index else "#d62728") for m in means.index]
        ax.barh(means.index, means.values, xerr=stds.values, capsize=2.5, color=colors, alpha=0.9)
        ax.set_xlim(0.0, 1.09)
        ax.set_title(f"{ds} (p=0.0, n=10)")
        ax.set_xlabel("Validation Macro F1 (Mean ± SD)")
        for i, v in enumerate(means.values):
            ax.text(min(v + 0.015, 1.01), i, f"{v:.3f}", va="center", fontsize=7.2)
    fig.suptitle("Figure 06: Classical (incl. CompactMLP & Tuned_RFF) vs. Quantum DRQ (Validation Splits, Test Locked)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig06_classical_vs_quantum_comparison")

    # Figures 07 & 08: Macro F1 & Balanced Accuracy vs Noise Probability
    policies_traj = ["FixedDRQ_L4", "NonEntanglingDRQ_Best", "global_best_fixed", "noise_unaware", "rule_based", "budget_constrained_val", "objective_adaptive", "estimated_noise_adaptive"]
    for fig_num, metric, ylabel, stem in [
        ("07", "val_macro_f1", "Validation Macro F1 (Mean ± SD)", "fig07_macro_f1_vs_noise"),
        ("08", "val_balanced_accuracy", "Validation Balanced Accuracy (Mean ± SD)", "fig08_balanced_accuracy_vs_noise"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))
        for ax, ds in zip(axes, datasets, strict=False):
            sub = dfp[(dfp["dataset"] == ds) & (dfp["policy"].isin(policies_traj))]
            gm = sub.groupby(["policy", "noise_rate"])[metric].mean().unstack(0)
            gs = sub.groupby(["policy", "noise_rate"])[metric].std().unstack(0).fillna(0.0)
            for pol in policies_traj:
                if pol in gm.columns:
                    ax.errorbar(gm.index, gm[pol], yerr=gs[pol], marker="o", capsize=2.5, lw=1.6, label=pol)
            ax.set_title(f"{ds} (Depolarizing, n=10)")
            ax.set_xlabel("Physical Noise Rate p")
            ax.set_ylabel(ylabel)
            ax.set_ylim(0.50, 1.02)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6.5)
        fig.suptitle(f"Figure {fig_num}: {ylabel.split(' (')[0]} vs. Noise Rate (Validation Splits, Test Locked)", fontweight="bold")
        fig.tight_layout()
        _save_fig(fig, stem)

    # Figure 09 & Figure 10: Selected Circuit Depth & CNOT Count vs Noise
    for fig_num, metric, ylabel, stem in [
        ("09", "circuit_depth", "Canonical DAG Logical Depth (Mean)", "fig09_selected_depth_vs_noise"),
        ("10", "cnot_gates", "Two-Qubit CNOT Count (Mean)", "fig10_cnot_count_comparison"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
        p_res = ["FixedDRQ_L4", "noise_unaware", "rule_based", "budget_constrained_val", "unconstrained_val_tuned", "objective_adaptive"]
        for ax, ds in zip(axes, datasets, strict=False):
            gm = dfp[(dfp["dataset"] == ds) & (dfp["policy"].isin(p_res))].groupby(["policy", "noise_rate"])[metric].mean().unstack(0)
            for pol in p_res:
                if pol in gm.columns:
                    ax.plot(gm.index, gm[pol], marker="s", lw=1.8, label=pol)
            ax.set_title(f"{ds} (n=10)")
            ax.set_xlabel("Physical Noise Rate p")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle(f"Figure {fig_num}: {ylabel} Across Selection Policies (Validation Splits)", fontweight="bold")
        fig.tight_layout()
        _save_fig(fig, stem)

    # Figure 11: Performance-Resource Pareto Frontier at p=0.050
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    for ax, ds in zip(axes, datasets, strict=False):
        sub_c = df_cand[(df_cand["dataset"] == ds) & (df_cand["noise_rate"] == 0.050)].groupby("arch_id")[["cnot_gates", "val_macro_f1"]].mean()
        ax.scatter(sub_c["cnot_gates"], sub_c["val_macro_f1"], s=55, color="#9ca3af", label="Candidate Pool (12 archs)")
        for aid, r in sub_c.iterrows():
            ax.annotate(aid, (r["cnot_gates"] + 0.15, r["val_macro_f1"]), fontsize=6.5, color="#4b5563")
        sub_p = dfp[(dfp["dataset"] == ds) & (dfp["noise_rate"] == 0.050) & (dfp["policy"].isin(["FixedDRQ_L4", "budget_constrained_val", "objective_adaptive"]))].groupby("policy")[["cnot_gates", "val_macro_f1"]].mean()
        for pol, r in sub_p.iterrows():
            ax.scatter(r["cnot_gates"], r["val_macro_f1"], s=110, marker="*", label=pol)
        ax.set_title(f"{ds} (p = 0.050)")
        ax.set_xlabel("Two-Qubit CNOT Gates")
        ax.set_ylabel("Mean Validation Macro F1")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Figure 11: Performance-Resource Pareto Frontier (Candidate Pool & Policies at p=0.050)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig11_pareto_frontier")

    # Figure 12: Ablation Studies (Panel A: Penalty Ablations at p=0.050; Panel B: Multi-Channel Known-p vs Bell-Estimated)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    ab_sub = df_ab[df_ab["noise_rate"] == 0.050].groupby(["dataset", "ablation_variant"])["val_macro_f1"].mean().unstack(0)
    ab_sub.plot(kind="barh", ax=axes[0])
    axes[0].set_xlim(0.65, 1.02)
    axes[0].set_xlabel("Mean Validation Macro F1 (p = 0.050, n=10)")
    axes[0].set_title("Penalty & Constraint Ablations")
    axes[0].grid(True, axis="x", alpha=0.3)

    nc_sub = df_nc[(df_nc["noise_rate"] == 0.050) & (df_nc["policy"].isin(["FixedDRQ_L4", "objective_adaptive", "estimated_noise_adaptive", "rule_based", "estimated_rule_based"]))].groupby(["noise_channel", "policy"])["val_macro_f1"].mean().unstack(1)
    nc_sub.plot(kind="bar", ax=axes[1])
    axes[1].set_ylim(0.65, 1.02)
    axes[1].set_ylabel("Mean Validation Macro F1 (p = 0.050, n=10)")
    axes[1].set_title("Multi-Channel Noise: Known-p vs. Bell Probe p_est")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.suptitle("Figure 12: Ablation Studies — Controller Penalties & Channel Generalization (Validation Splits)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig12_ablation_study_results")

    # Figure 13: Paired Performance Differences & 95% Bootstrap CIs
    sub_f = stat_df[stat_df["policy"] == "objective_adaptive"].copy()
    sub_f["label"] = sub_f["dataset"] + " | p=" + sub_f["noise_rate"].map(lambda v: f"{v:.3f}")
    y_pos = np.arange(len(sub_f))
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.2), sharey=True)
    axes[0].axvline(0.0, color="black", linestyle="--", lw=1)
    err_lo = sub_f["mean_f1_diff"] - sub_f["f1_diff_ci95_low"]
    err_hi = sub_f["f1_diff_ci95_high"] - sub_f["mean_f1_diff"]
    axes[0].errorbar(sub_f["mean_f1_diff"], y_pos, xerr=[err_lo, err_hi], fmt="o", capsize=3, color="#1f77b4")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(sub_f["label"], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Paired Δ Macro F1 (ObjectiveAdaptive - FixedDRQ_L4, 95% Bootstrap CI)")
    axes[0].set_title("Effect Size & Bootstrap Uncertainty")
    axes[0].grid(True, alpha=0.3)

    axes[1].barh(y_pos, sub_f["cnot_reduction_pct"], color="#2ca02c", alpha=0.85)
    axes[1].axvline(0.0, color="black", linestyle="--", lw=1)
    axes[1].set_xlabel("Mean CNOT Gate Reduction (%) vs. FixedDRQ_L4")
    axes[1].set_title("Two-Qubit Resource Savings")
    axes[1].grid(True, alpha=0.3)
    fig.suptitle("Figure 13: Paired Performance Differences & Bootstrap Intervals (Validation Splits, Test Locked)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig13_paired_differences_forest_plot")

    # Figure 14: Hardware-Inspired Aer Simulation (10 seeds, full BC val split)
    df_hw["short_label"] = df_hw["model_label"].apply(lambda s: "ObjectiveAdaptive" if s.startswith("ObjectiveAdaptive") else s)
    hm = df_hw.groupby("short_label")[["ideal_aer_macro_f1", "hw_inspired_macro_f1", "mean_state_fidelity"]].mean()
    hs = df_hw.groupby("short_label")[["ideal_aer_macro_f1", "hw_inspired_macro_f1", "mean_state_fidelity"]].std().fillna(0.0)
    xp = np.arange(len(hm))
    w = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    axes[0].bar(xp - w / 2, hm["ideal_aer_macro_f1"], yerr=hs["ideal_aer_macro_f1"], capsize=3, width=w, label="Ideal Aer (1024 shots)")
    axes[0].bar(xp + w / 2, hm["hw_inspired_macro_f1"], yerr=hs["hw_inspired_macro_f1"], capsize=3, width=w, label="HW-Inspired Aer (1024 shots)")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(hm.index, rotation=10, ha="right", fontsize=8.5)
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_ylabel("Macro F1 (Mean ± SD, n=10)")
    axes[0].set_title("Ideal vs. Transmon-Inspired Aer Macro F1")
    axes[0].legend(fontsize=8)

    axes[1].bar(xp, hm["mean_state_fidelity"], yerr=hs["mean_state_fidelity"], capsize=3, color="#2ca02c")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(hm.index, rotation=10, ha="right", fontsize=8.5)
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_ylabel("Density-Matrix State Fidelity")
    axes[1].set_title("Aer Open-System State Fidelity (Assumed Params)")
    fig.suptitle("Figure 14: Hardware-Inspired Qiskit Aer Simulation (Assumed Transmon Params — NOT Physical QPU)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig14_hardware_inspired_simulation")

    # Figure 15: Computational Overhead Analysis (Library Search Cost vs Selected Inference Time)
    oh_grp = dfp.groupby(["dataset", "policy"])[["total_library_train_time_s", "selected_inference_time_s"]].mean().reset_index()
    keep_oh = ["FixedDRQ_L4", "rule_based", "noise_unaware", "budget_constrained_val", "objective_adaptive"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    piv_tr = oh_grp[oh_grp["policy"].isin(keep_oh)].pivot(index="policy", columns="dataset", values="total_library_train_time_s").loc[keep_oh]
    piv_inf = oh_grp[oh_grp["policy"].isin(keep_oh)].pivot(index="policy", columns="dataset", values="selected_inference_time_s").loc[keep_oh]
    piv_tr.plot(kind="bar", ax=axes[0])
    axes[0].set_ylabel("Total Offline Training + Library Cost (s)")
    axes[0].set_title("Amortized Search + Candidate Library Training Time")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(True, axis="y", alpha=0.3)

    piv_inf.plot(kind="bar", ax=axes[1])
    axes[1].set_ylabel("Selected Model Validation Inference Time (s)")
    axes[1].set_title("Deployment / Selected Circuit Inference Time")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.suptitle("Figure 15: Computational Overhead Decomposition — Offline Library Cost vs. Inference Savings", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig15_computational_overhead_analysis")


def _write_table_pair(stem: str, df: pd.DataFrame, caption: str, source_note: str) -> dict:
    csv_p = TAB_DIR / f"{stem}.csv"
    tex_p = TAB_DIR / f"{stem}.tex"
    df.to_csv(csv_p, index=False)
    latex_str = df.to_latex(index=False, float_format="%.4f", escape=True)
    header = f"% Source Data: {source_note}\n% Generator: scripts/run_phase13c_analysis_tables_and_figures.py\n% Caption: {caption}\n"
    tex_p.write_text(header + latex_str, encoding="utf-8")
    return {"table": stem, "rows": len(df), "source": source_note, "generator": "scripts/run_phase13c_analysis_tables_and_figures.py"}


def generate_publication_tables(desc_df: pd.DataFrame, stat_df: pd.DataFrame) -> list[dict]:
    """Generate all 12 verified CSV and LaTeX tables with exact provenance."""
    dfp = pd.read_csv(V3_1_DIR / "full_policy_comparison_v3_1.csv")
    df_ab = pd.read_csv(V3_1_DIR / "full_ablation_studies_v3_1.csv")
    df_nc = pd.read_csv(V3_1_DIR / "full_noise_channel_robustness_v3_1.csv")
    df_hw = pd.read_csv(V3_1_DIR / "full_hardware_inspired_v3_1.csv")
    df_res = pd.read_csv(PROJECT_ROOT / "CIRCUIT_RESOURCE_VERIFICATION.csv")

    provenance = []

    t01 = pd.DataFrame([
        {"dataset": "breast_cancer", "source": "sklearn.datasets.load_breast_cancer", "n_samples": 569, "raw_features": 30, "n_qubits": 4, "train_val_test": "341 / 114 / 114", "independence": "repeated_holdout_dependent"},
        {"dataset": "moons", "source": "make_moons(n=200, noise=0.15, random_state=seed)", "n_samples": 200, "raw_features": 2, "n_qubits": 2, "train_val_test": "120 / 40 / 40", "independence": "independent_synthetic"},
        {"dataset": "circles", "source": "make_circles(n=200, noise=0.10, factor=0.5, random_state=seed)", "n_samples": 200, "raw_features": 2, "n_qubits": 2, "train_val_test": "120 / 40 / 40", "independence": "independent_synthetic"},
    ])
    provenance.append(_write_table_pair("tab01_dataset_characteristics", t01, "Canonical benchmark dataset characteristics (src/datasets/dataset_loader.py).", "src/datasets/dataset_loader.py"))

    t02 = pd.DataFrame([
        {"parameter": "protocol_version", "value": "3.1-phase13c"},
        {"parameter": "seeds_n10", "value": "[42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512]"},
        {"parameter": "depolarizing_noise_rates", "value": "[0.000, 0.001, 0.005, 0.010, 0.020, 0.050]"},
        {"parameter": "extra_noise_channels", "value": "amplitude_damping, phase_damping, bit_flip at [0.005, 0.020, 0.050]"},
        {"parameter": "training_epochs_batch_lr", "value": "25 epochs, batch_size=16, Adam lr=0.06, patience=8, logit_scale=3.0"},
        {"parameter": "resource_budget_v3_1", "value": "max_qubits=4, max_depth=35, max_cnot=24, max_total_gates=100, max_params=80"},
        {"parameter": "objective_penalties", "value": "lambda_g=0.15, lambda_d=0.10, lambda_r=0.20"},
        {"parameter": "held_out_test_split", "value": "LOCKED (test_split_accessed=False)"},
    ])
    provenance.append(_write_table_pair("tab02_experimental_configurations", t02, "Frozen Protocol v3.1 configuration summary.", "configs/revised_protocol_v3_1.yaml"))

    t03 = df_res[["n_qubits", "arch_id", "canonical_dag_depth", "canonical_cnot_gates", "total_logical_gates", "circuit_trainable_params", "readout_params", "total_trainable_params", "transpiled_opt2_depth", "feasible_canonical_proto31"]]
    provenance.append(_write_table_pair("tab03_candidate_quantum_architectures", t03, "Canonical ASAP DAG gate, depth, parameter counts and feasibility for all 24 architectures.", "CIRCUIT_RESOURCE_VERIFICATION.csv"))

    t04 = pd.read_csv(STAT_DIR / "full_classical_summary_v3_1.csv")
    provenance.append(_write_table_pair("tab04_classical_baselines", t04, "Classical comparator validation metrics (n=10 seeds) incl. CompactMLP & Tuned_RFF.", "results_v3_1/full_classical_baselines_v3_1.csv"))

    t05 = desc_df[desc_df["policy"].isin(["FixedDRQ_L1", "FixedDRQ_L2", "FixedDRQ_L4", "FixedDRQ_L6", "NonEntanglingDRQ_Best", "global_best_fixed", "noise_unaware", "rule_based", "budget_constrained_val", "unconstrained_val_tuned"])]
    provenance.append(_write_table_pair("tab05_quantum_baselines", t05, "Quantum baseline policy metrics across datasets and depolarizing noise rates (n=10 seeds).", "results_v3_1/statistics/full_descriptive_stats_v3_1.csv"))

    t06 = desc_df[desc_df["policy"].isin(["objective_adaptive", "estimated_noise_adaptive", "FixedDRQ_L4", "budget_constrained_val"])]
    provenance.append(_write_table_pair("tab06_proposed_model_results", t06, "Proposed known-p and Bell-probe estimated-noise NA-ADR-HQNN vs key comparators (n=10).", "results_v3_1/statistics/full_descriptive_stats_v3_1.csv"))

    t07 = df_nc.groupby(["noise_channel", "dataset", "noise_rate", "policy"])[["val_macro_f1", "val_balanced_accuracy", "val_mcc", "val_roc_auc", "cnot_gates", "circuit_depth"]].mean().reset_index()
    provenance.append(_write_table_pair("tab07_noise_robustness_multichannel", t07, "Multi-channel noise robustness (amplitude_damping, phase_damping, bit_flip) distinguishing known-p vs Bell-probe selection.", "results_v3_1/full_noise_channel_robustness_v3_1.csv"))

    t08 = dfp.groupby(["dataset", "noise_rate", "policy"])[["circuit_depth", "cnot_gates", "total_gates", "trainable_parameters"]].mean().reset_index()
    provenance.append(_write_table_pair("tab08_resource_consumption", t08, "Canonical circuit resource consumption by policy and noise level (n=10 seeds).", "results_v3_1/full_policy_comparison_v3_1.csv"))

    t09 = df_ab.groupby(["dataset", "noise_rate", "ablation_variant"])[["val_macro_f1", "val_balanced_accuracy", "val_loss", "cnot_gates", "circuit_depth"]].mean().reset_index()
    provenance.append(_write_table_pair("tab09_ablation_studies", t09, "Controller penalty and constraint ablation studies (n=10 seeds).", "results_v3_1/full_ablation_studies_v3_1.csv"))

    provenance.append(_write_table_pair("tab10_statistical_analysis", stat_df, "Paired differences, 95% bootstrap CIs, effect sizes, and Holm-adjusted p-values (n=10).", "results_v3_1/statistics/full_statistical_analysis_v3_1.csv"))

    t11 = (
        dfp.groupby(["dataset", "policy"])
        .agg(
            n_candidates_evaluated=("n_candidates_evaluated", "mean"),
            cand_train_time_mean_s=("cand_train_time_s", "mean"),
            cand_train_time_median_s=("cand_train_time_s", "median"),
            total_library_train_time_mean_s=("total_library_train_time_s", "mean"),
            total_library_train_time_median_s=("total_library_train_time_s", "median"),
            noisy_val_eval_time_s=("noisy_val_eval_time_s", "mean"),
            selection_time_s=("selection_time_s", "mean"),
            bell_probe_overhead_s=("bell_probe_overhead_s", "mean"),
            selected_inference_time_s=("selected_inference_time_s", "mean"),
            circuit_depth=("circuit_depth", "mean"),
            cnot_gates=("cnot_gates", "mean"),
            trainable_parameters=("trainable_parameters", "mean"),
        )
        .reset_index()
    )
    provenance.append(_write_table_pair("tab11_computational_overhead", t11, "Decomposed training, candidate search, Bell probe, selection, and selected inference times (n=10).", "results_v3_1/full_policy_comparison_v3_1.csv"))

    t12 = df_hw.copy()
    t12["short_label"] = t12["model_label"].apply(lambda s: "ObjectiveAdaptive" if s.startswith("ObjectiveAdaptive") else s)
    t12_sum = t12.groupby("short_label").agg(
        n_seeds=("seed", "count"),
        n_samples=("n_samples", "first"),
        transpiled_depth=("transpiled_depth", "mean"),
        transpiled_cx=("transpiled_cx_count", "mean"),
        ideal_aer_f1_mean=("ideal_aer_macro_f1", "mean"),
        hw_inspired_f1_mean=("hw_inspired_macro_f1", "mean"),
        hw_inspired_f1_std=("hw_inspired_macro_f1", "std"),
        f1_retention_mean=("f1_retention_ratio", "mean"),
        state_fidelity_mean=("mean_state_fidelity", "mean"),
        state_fidelity_std=("mean_state_fidelity", "std"),
    ).reset_index()
    provenance.append(_write_table_pair("tab12_hardware_inspired_simulation", t12_sum, "Hardware-inspired Aer density-matrix evaluation (assumed transmon parameters, n=10 seeds).", "results_v3_1/full_hardware_inspired_v3_1.csv"))

    pd.DataFrame(provenance).to_csv(TAB_DIR / "table_provenance_index.csv", index=False)
    return provenance


def main() -> None:
    desc_df, stat_df = compute_all_statistics()
    generate_conceptual_figures_01_to_04()
    generate_empirical_figures_05_to_15(stat_df)
    prov = generate_publication_tables(desc_df, stat_df)
    print(f"Completed Phase 13C Analysis: {len(stat_df)} statistical rows, 15 figure sets (PNG/PDF/SVG), {len(prov)} CSV+LaTeX tables.")


if __name__ == "__main__":
    main()
