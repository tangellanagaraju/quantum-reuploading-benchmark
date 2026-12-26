"""
scripts/run_full_analysis_and_figures_v2.py
===========================================
Phase 13A — Confirmatory 10-Seed Statistical Analysis & Publication Figures
Computes strict per-(dataset, noise_rate) paired statistical tests (n=10 seeds,
no pooling across noise levels), Holm-Bonferroni & BH-FDR adjustments, paired
bootstrap 95% CIs, effect sizes, and 6 publication figure sets (PNG 300 DPI, PDF, SVG)
directly from verified `results_v2/full/` CSVs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.statistical_analysis import (  # noqa: E402
    adjust_p_values,
    cohens_dz,
    paired_bootstrap_ci,
    paired_t_test,
    permutation_test_paired,
    rank_biserial_correlation,
    relative_reduction_pct,
    wilcoxon_test,
)

FULL_DIR = PROJECT_ROOT / "results_v2" / "full"
FIG_DIR = FULL_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def compute_confirmatory_stats() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(FULL_DIR / "full_policy_comparison.csv")
    rows = []
    for ds in sorted(df["dataset"].unique()):
        for p in sorted(df["noise_rate"].unique()):
            sub_base = df[
                (df["dataset"] == ds)
                & (df["noise_rate"] == p)
                & (df["policy"] == "FixedDRQ_L4")
            ].sort_values("seed")
            y_base = sub_base["val_macro_f1"].to_numpy(dtype=float)
            c_base = sub_base["cnot_gates"].to_numpy(dtype=float)

            for pol in [
                "objective_adaptive",
                "rule_based",
                "noise_unaware",
                "resource_unaware",
                "per_noise_val_tuned",
            ]:
                sub_pol = df[
                    (df["dataset"] == ds)
                    & (df["noise_rate"] == p)
                    & (df["policy"] == pol)
                ].sort_values("seed")
                y_pol = sub_pol["val_macro_f1"].to_numpy(dtype=float)
                c_pol = sub_pol["cnot_gates"].to_numpy(dtype=float)

                diff = y_pol - y_base
                shapiro_p = 1.0
                if len(diff) >= 3 and np.std(diff) > 0:
                    shapiro_p = float(stats.shapiro(diff).pvalue)

                t_res = paired_t_test(y_pol, y_base)
                w_res = wilcoxon_test(y_pol, y_base)
                perm_res = permutation_test_paired(y_pol, y_base, n_permutations=2000, seed=42)
                ci_res = paired_bootstrap_ci(y_pol, y_base, statistic="mean", n_bootstraps=2000, seed=42)

                rows.append({
                    "dataset": ds,
                    "noise_rate": float(p),
                    "policy": pol,
                    "baseline": "FixedDRQ_L4",
                    "n_pairs": int(len(y_pol)),
                    "mean_f1_policy": float(np.mean(y_pol)),
                    "std_f1_policy": float(np.std(y_pol, ddof=1)),
                    "mean_f1_baseline": float(np.mean(y_base)),
                    "std_f1_baseline": float(np.std(y_base, ddof=1)),
                    "mean_f1_diff": float(np.mean(diff)),
                    "ci95_diff_lower": float(ci_res["ci_lower"]),
                    "ci95_diff_upper": float(ci_res["ci_upper"]),
                    "mean_cnot_policy": float(np.mean(c_pol)),
                    "mean_cnot_baseline": float(np.mean(c_base)),
                    "cnot_reduction_pct": relative_reduction_pct(float(np.mean(c_base)), float(np.mean(c_pol))),
                    "shapiro_diff_p": shapiro_p,
                    "cohens_dz": cohens_dz(y_pol, y_base),
                    "rank_biserial_r": rank_biserial_correlation(y_pol, y_base),
                    "paired_t_stat": float(t_res["statistic"]),
                    "paired_t_p_raw": float(t_res["p_value"]),
                    "wilcoxon_stat": float(w_res["statistic"]),
                    "wilcoxon_p_raw": float(w_res["p_value"]),
                    "permutation_p_raw": float(perm_res["p_value"]),
                })

    out_df = pd.DataFrame(rows)
    out_df["paired_t_p_holm"] = np.nan
    out_df["wilcoxon_p_holm"] = np.nan
    out_df["wilcoxon_p_fdr_bh"] = np.nan

    # Adjust p-values across tested noise rates within each (dataset, policy) family
    for (_, _), idx in out_df.groupby(["dataset", "policy"]).groups.items():
        idx_list = sorted(idx)
        t_raws = out_df.loc[idx_list, "paired_t_p_raw"].to_list()
        w_raws = out_df.loc[idx_list, "wilcoxon_p_raw"].to_list()
        out_df.loc[idx_list, "paired_t_p_holm"] = adjust_p_values(t_raws, method="holm")
        out_df.loc[idx_list, "wilcoxon_p_holm"] = adjust_p_values(w_raws, method="holm")
        out_df.loc[idx_list, "wilcoxon_p_fdr_bh"] = adjust_p_values(w_raws, method="fdr_bh")

    out_df["significant_f1_diff_holm_05"] = out_df["wilcoxon_p_holm"] < 0.05
    out_df.to_csv(FULL_DIR / "full_statistical_revalidation.csv", index=False)

    # Also summarize descriptive means +/- std per (dataset, noise_rate, policy)
    dfp = pd.read_csv(FULL_DIR / "full_policy_comparison.csv")
    desc = (
        dfp.groupby(["dataset", "noise_rate", "policy"])
        .agg(
            n_seeds=("seed", "count"),
            mean_macro_f1=("val_macro_f1", "mean"),
            std_macro_f1=("val_macro_f1", "std"),
            mean_bal_acc=("val_balanced_accuracy", "mean"),
            mean_mcc=("val_mcc", "mean"),
            mean_val_loss=("val_loss", "mean"),
            mean_cnot_gates=("cnot_gates", "mean"),
            mean_circuit_depth=("circuit_depth", "mean"),
        )
        .reset_index()
    )
    desc.to_csv(FULL_DIR / "full_policy_summary_stats.csv", index=False)
    return out_df, desc


def _save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_figures(stat_df: pd.DataFrame) -> None:
    dfc = pd.read_csv(FULL_DIR / "full_classical_baselines.csv")
    dfp = pd.read_csv(FULL_DIR / "full_policy_comparison.csv")
    dfb = pd.read_csv(FULL_DIR / "full_bell_probe_results.csv")
    dfh = pd.read_csv(FULL_DIR / "full_hardware_inspired_results.csv")
    datasets = ["breast_cancer", "moons", "circles"]

    # Fig 01: Classical vs Quantum (p=0.0, 10 seeds mean +/- std)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    for ax, ds in zip(axes, datasets, strict=False):
        c_grp = dfc[(dfc["dataset"] == ds) & (dfc["feature_space"] == "Reduced_Features")].groupby("model")["val_macro_f1"]
        q_grp = dfp[(dfp["dataset"] == ds) & (dfp["noise_rate"] == 0.0) & (dfp["policy"].isin(["FixedDRQ_L2", "FixedDRQ_L4", "FixedDRQ_L6", "objective_adaptive"]))].groupby("policy")["val_macro_f1"]
        means = pd.concat([c_grp.mean(), q_grp.mean()])
        stds = pd.concat([c_grp.std(), q_grp.std()]).fillna(0.0)
        colors = ["#808080" if "Dummy" in m else ("#1f77b4" if m in c_grp.mean().index else "#d62728") for m in means.index]
        ax.barh(means.index, means.values, xerr=stds.values, capsize=3, color=colors, alpha=0.9)
        ax.set_xlim(0.0, 1.08)
        ax.set_title(f"{ds} (p=0.0, n=10 seeds)")
        ax.set_xlabel("Validation Macro F1")
        for idx, val in enumerate(means.values):
            ax.text(min(val + 0.02, 1.01), idx, f"{val:.3f}", va="center", fontsize=7.5)
    fig.suptitle("Phase 13A Confirmatory: Classical vs. Corrected Quantum DRQ (p = 0.0, n = 10 Seeds)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "v2_full_fig01_classical_vs_quantum")

    # Fig 02: Policy Noise Resilience (3 datasets, mean +/- std)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    policies_plot = ["FixedDRQ_L4", "FixedDRQ_L6", "objective_adaptive", "rule_based", "noise_unaware", "per_noise_val_tuned"]
    for ax, ds in zip(axes, datasets, strict=False):
        sub = dfp[(dfp["dataset"] == ds) & (dfp["policy"].isin(policies_plot))]
        grp_m = sub.groupby(["policy", "noise_rate"])["val_macro_f1"].mean().unstack(0)
        grp_s = sub.groupby(["policy", "noise_rate"])["val_macro_f1"].std().unstack(0).fillna(0.0)
        for pol in policies_plot:
            if pol in grp_m.columns:
                ax.errorbar(grp_m.index, grp_m[pol], yerr=grp_s[pol], marker="o", capsize=2.5, linewidth=1.8, label=pol)
        ax.set_title(f"{ds} (Depolarizing Noise)")
        ax.set_xlabel("Physical Noise Rate p")
        ax.set_ylabel("Validation Macro F1 (Mean ± SD)")
        ax.set_ylim(0.55, 1.03)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Phase 13A Confirmatory: Controller Policy Comparison Under Depolarizing Noise (n = 10 Seeds)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "v2_full_fig02_policy_noise_resilience")

    # Fig 03: Resource-Performance Trade-Off at p=0.050
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    for ax, ds in zip(axes, datasets, strict=False):
        sub = dfp[(dfp["dataset"] == ds) & (dfp["noise_rate"] == 0.050)].groupby("policy")[["cnot_gates", "val_macro_f1"]].mean()
        for pol, row in sub.iterrows():
            ax.scatter(row["cnot_gates"], row["val_macro_f1"], s=85)
            ax.annotate(pol, (row["cnot_gates"] + 0.15, row["val_macro_f1"]), fontsize=7)
        ax.set_title(f"{ds} (p = 0.050)")
        ax.set_xlabel("Mean Two-Qubit CNOT Gates")
        ax.set_ylabel("Mean Validation Macro F1")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Phase 13A Confirmatory: CNOT Resource vs. Macro F1 Trade-Off (p = 0.050, n = 10 Seeds)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "v2_full_fig03_cnot_pareto_tradeoff")

    # Fig 04: Bell-State Probe Non-Identifiability across all 6 noise rates
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    sub_b = dfb[dfb["shots"].isna()]
    for ch in ["depolarizing", "bit_flip", "amplitude_damping", "phase_damping"]:
        sc = sub_b[sub_b["noise_model"] == ch].sort_values("true_p")
        ax.plot(sc["true_p"], sc["estimated_p_eff"], marker="s", linewidth=2, label=ch)
    ax.plot([0, 0.05], [0, 0.05], "k--", alpha=0.6, label="Ideal Identity (p_est = p_true)")
    ax.set_title("Bell-State Parity Probe (<Z0 Z1>) Channel Non-Identifiability (6 Noise Rates)")
    ax.set_xlabel("Injected Physical Noise Rate p_true")
    ax.set_ylabel("Inferred Effective Rate p_est")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _save_fig(fig, "v2_full_fig04_bell_probe_identifiability")

    # Fig 05: Checkpoint-Matched Hardware-Inspired Aer Evaluation (10 seeds full validation split)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    dfh["short_label"] = dfh["model_label"].apply(lambda x: "ObjectiveAdaptive" if x.startswith("ObjectiveAdaptive") else x)
    grp_m = dfh.groupby("short_label")[["ideal_aer_macro_f1", "hw_inspired_macro_f1", "mean_state_fidelity"]].mean()
    grp_s = dfh.groupby("short_label")[["ideal_aer_macro_f1", "hw_inspired_macro_f1", "mean_state_fidelity"]].std().fillna(0.0)
    x_pos = np.arange(len(grp_m))
    w = 0.35
    axes[0].bar(x_pos - w / 2, grp_m["ideal_aer_macro_f1"], yerr=grp_s["ideal_aer_macro_f1"], capsize=3, width=w, label="Ideal Aer (1024 shots)")
    axes[0].bar(x_pos + w / 2, grp_m["hw_inspired_macro_f1"], yerr=grp_s["hw_inspired_macro_f1"], capsize=3, width=w, label="HW-Inspired Aer (1024 shots)")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(grp_m.index, rotation=12, ha="right", fontsize=8.5)
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_ylabel("Macro F1 (Mean ± SD, n=10)")
    axes[0].set_title("Ideal vs. HW-Inspired Classification F1")
    axes[0].legend(fontsize=8)

    axes[1].bar(x_pos, grp_m["mean_state_fidelity"], yerr=grp_s["mean_state_fidelity"], capsize=3, color="#2ca02c")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(grp_m.index, rotation=12, ha="right", fontsize=8.5)
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_ylabel("Density-Matrix State Fidelity")
    axes[1].set_title("Aer Open-System State Fidelity (Transpiled)")
    fig.suptitle("Phase 13A Confirmatory: Hardware-Inspired Aer Evaluation (n = 10 Seeds, Full BC Val Split)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "v2_full_fig05_hardware_inspired_checkpoints")

    # Fig 06: Forest Plot of 95% Paired Bootstrap CIs for ObjectiveAdaptive vs FixedDRQ_L4
    sub_obj = stat_df[stat_df["policy"] == "objective_adaptive"].copy()
    sub_obj["label"] = sub_obj["dataset"] + " | p=" + sub_obj["noise_rate"].map(lambda v: f"{v:.3f}")
    y_idx = np.arange(len(sub_obj))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2), sharey=True)
    axes[0].axvline(0.0, color="black", linestyle="--", linewidth=1)
    xerr_low = sub_obj["mean_f1_diff"] - sub_obj["ci95_diff_lower"]
    xerr_high = sub_obj["ci95_diff_upper"] - sub_obj["mean_f1_diff"]
    axes[0].errorbar(sub_obj["mean_f1_diff"], y_idx, xerr=[xerr_low, xerr_high], fmt="o", capsize=3, color="#1f77b4")
    axes[0].set_yticks(y_idx)
    axes[0].set_yticklabels(sub_obj["label"], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Paired Δ Macro F1 (ObjectiveAdaptive - FixedDRQ_L4, 95% Bootstrap CI)")
    axes[0].set_title("Classification Performance Difference")
    axes[0].grid(True, alpha=0.3)

    axes[1].barh(y_idx, sub_obj["cnot_reduction_pct"], color="#2ca02c", alpha=0.85)
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Mean CNOT Gate Reduction (%) vs. FixedDRQ_L4")
    axes[1].set_title("Two-Qubit CNOT Resource Savings")
    axes[1].grid(True, alpha=0.3)
    fig.suptitle("Phase 13A Confirmatory Forest Plot: Performance vs. CNOT Savings (n = 10 Seeds)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "v2_full_fig06_statistical_forest_plot")


def main() -> None:
    stat_df, desc_df = compute_confirmatory_stats()
    generate_figures(stat_df)
    print(f"Saved full_statistical_revalidation.csv ({len(stat_df)} rows), full_policy_summary_stats.csv ({len(desc_df)} rows), and 6 figure sets to {FIG_DIR}")


if __name__ == "__main__":
    main()
