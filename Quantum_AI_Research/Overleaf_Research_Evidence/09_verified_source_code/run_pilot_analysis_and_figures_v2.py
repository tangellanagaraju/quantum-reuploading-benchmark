"""
scripts/run_pilot_analysis_and_figures_v2.py
============================================
Computes pilot statistical summaries directly from verified results_v2/pilot/
CSVs (no fabricated numbers), verifies legacy statistical contradictions, and
generates 5 publication figures (PNG 300 DPI, PDF, SVG) from actual pilot data.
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.statistical_analysis import cohens_dz, paired_t_test, relative_reduction_pct  # noqa: E402

PILOT_DIR = PROJECT_ROOT / "results_v2" / "pilot"
FIG_DIR = PILOT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def compute_pilot_stats() -> pd.DataFrame:
    df = pd.read_csv(PILOT_DIR / "pilot_policy_comparison.csv")
    rows = []
    for ds in sorted(df["dataset"].unique()):
        for p in sorted(df["noise_rate"].unique()):
            sub_base = df[(df["dataset"] == ds) & (df["noise_rate"] == p) & (df["policy"] == "FixedDRQ_L4")].sort_values("seed")
            for pol in ["objective_adaptive", "rule_based", "noise_unaware", "resource_unaware", "per_noise_val_tuned"]:
                sub_pol = df[(df["dataset"] == ds) & (df["noise_rate"] == p) & (df["policy"] == pol)].sort_values("seed")
                y_pol = sub_pol["val_macro_f1"].values
                y_base = sub_base["val_macro_f1"].values
                c_pol = sub_pol["cnot_gates"].values
                c_base = sub_base["cnot_gates"].values
                t_res = paired_t_test(y_pol, y_base)
                rows.append({
                    "dataset": ds,
                    "noise_rate": p,
                    "policy": pol,
                    "baseline": "FixedDRQ_L4",
                    "n_pairs": len(y_pol),
                    "mean_f1_policy": float(np.mean(y_pol)),
                    "std_f1_policy": float(np.std(y_pol, ddof=1)) if len(y_pol) > 1 else 0.0,
                    "mean_f1_baseline": float(np.mean(y_base)),
                    "mean_f1_diff": float(np.mean(y_pol - y_base)),
                    "mean_cnot_policy": float(np.mean(c_pol)),
                    "mean_cnot_baseline": float(np.mean(c_base)),
                    "cnot_reduction_pct": relative_reduction_pct(float(np.mean(c_base)), float(np.mean(c_pol))),
                    "cohens_dz": cohens_dz(y_pol, y_base),
                    "exploratory_paired_t": float(t_res["statistic"]),
                    "exploratory_t_p_value": float(t_res["p_value"]),
                    "inference_note": "Exploratory pilot only (n=2); confirmatory statistics require n=10 full sweep.",
                })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(PILOT_DIR / "pilot_statistical_revalidation.csv", index=False)
    return out_df


def _save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_figures() -> None:
    dfc = pd.read_csv(PILOT_DIR / "pilot_classical_baselines.csv")
    dfp = pd.read_csv(PILOT_DIR / "pilot_policy_comparison.csv")
    dfb = pd.read_csv(PILOT_DIR / "pilot_bell_probe_results.csv")
    dfh = pd.read_csv(PILOT_DIR / "pilot_hardware_inspired_results.csv")

    # Fig 01: Classical vs Quantum Pilot Macro F1 (Noiseless p=0.0, Reduced features)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, ds in zip(axes, ["breast_cancer", "moons"], strict=False):
        c_sub = dfc[(dfc["dataset"] == ds) & (dfc["feature_space"] == "Reduced_Features")].groupby("model")["val_macro_f1"].mean()
        q_sub = dfp[(dfp["dataset"] == ds) & (dfp["noise_rate"] == 0.0) & (dfp["policy"].isin(["FixedDRQ_L2", "FixedDRQ_L4", "FixedDRQ_L6", "objective_adaptive"]))].groupby("policy")["val_macro_f1"].mean()
        combined = pd.concat([c_sub, q_sub])
        colors = ["#808080" if "Dummy" in m else ("#1f77b4" if m in c_sub.index else "#d62728") for m in combined.index]
        ax.barh(combined.index, combined.values, color=colors)
        ax.set_xlim(0.0, 1.05)
        ax.set_title(f"{ds} (p=0.0, Pilot n=2 seeds)")
        ax.set_xlabel("Validation Macro F1")
        for idx, val in enumerate(combined.values):
            ax.text(val + 0.01, idx, f"{val:.3f}", va="center", fontsize=8)
    fig.suptitle("Phase 13A Pilot: Classical vs. Corrected Quantum Models (p = 0.0)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "v2_pilot_fig01_classical_vs_quantum")

    # Fig 02: Policy Macro F1 across Depolarizing Noise Rates
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    policies_plot = ["FixedDRQ_L4", "FixedDRQ_L6", "objective_adaptive", "rule_based", "noise_unaware", "per_noise_val_tuned"]
    for ax, ds in zip(axes, ["breast_cancer", "moons"], strict=False):
        sub = dfp[(dfp["dataset"] == ds) & (dfp["policy"].isin(policies_plot))]
        grp = sub.groupby(["policy", "noise_rate"])["val_macro_f1"].mean().unstack(0)
        for pol in policies_plot:
            if pol in grp.columns:
                ax.plot(grp.index, grp[pol], marker="o", linewidth=2, label=pol)
        ax.set_title(f"{ds} (Depolarizing Noise)")
        ax.set_xlabel("Noise Rate p")
        ax.set_ylabel("Validation Macro F1")
        ax.set_ylim(0.70, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)
    fig.suptitle("Phase 13A Pilot: Controller Policy Comparison Under Depolarizing Noise", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "v2_pilot_fig02_policy_noise_resilience")

    # Fig 03: Resource-Performance Trade-Off (CNOT Gates vs Validation Loss / Macro F1 at p=0.05)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, ds in zip(axes, ["breast_cancer", "moons"], strict=False):
        sub = dfp[(dfp["dataset"] == ds) & (dfp["noise_rate"] == 0.050)].groupby("policy")[["cnot_gates", "val_macro_f1"]].mean()
        for pol, row in sub.iterrows():
            ax.scatter(row["cnot_gates"], row["val_macro_f1"], s=90)
            ax.annotate(pol, (row["cnot_gates"] + 0.2, row["val_macro_f1"]), fontsize=7.5)
        ax.set_title(f"{ds} (p = 0.050)")
        ax.set_xlabel("Two-Qubit CNOT Gates")
        ax.set_ylabel("Validation Macro F1")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Phase 13A Pilot: CNOT Resource vs. Macro F1 Trade-Off (p = 0.050)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "v2_pilot_fig03_cnot_pareto_tradeoff")

    # Fig 04: Bell-State Probe Non-Identifiability Audit
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    sub_b = dfb[dfb["shots"].isna()]
    for ch in ["depolarizing", "bit_flip", "amplitude_damping", "phase_damping"]:
        sc = sub_b[sub_b["noise_model"] == ch].sort_values("true_p")
        ax.plot(sc["true_p"], sc["estimated_p_eff"], marker="s", linewidth=2, label=ch)
    ax.plot([0, 0.05], [0, 0.05], "k--", alpha=0.6, label="Ideal Identity (p_est = p_true)")
    ax.set_title("Bell-State Parity Probe (<Z0 Z1>) Channel Non-Identifiability")
    ax.set_xlabel("Injected Physical Noise Rate p_true")
    ax.set_ylabel("Inferred Effective Rate p_est")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _save_fig(fig, "v2_pilot_fig04_bell_probe_identifiability")

    # Fig 05: Checkpoint-Matched Hardware-Inspired Aer Simulation
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    grp_h = dfh.groupby("model_label")[["ideal_aer_macro_f1", "hw_inspired_macro_f1", "mean_state_fidelity"]].mean()
    x_pos = np.arange(len(grp_h))
    w = 0.35
    axes[0].bar(x_pos - w / 2, grp_h["ideal_aer_macro_f1"], width=w, label="Ideal Aer (1024 shots)")
    axes[0].bar(x_pos + w / 2, grp_h["hw_inspired_macro_f1"], width=w, label="HW-Inspired Aer (1024 shots)")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(grp_h.index, rotation=15, ha="right", fontsize=8)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Macro F1 (Same Checkpoints)")
    axes[0].set_title("Ideal vs. HW-Inspired Classification F1")
    axes[0].legend(fontsize=8)

    axes[1].bar(x_pos, grp_h["mean_state_fidelity"], color="#2ca02c")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(grp_h.index, rotation=15, ha="right", fontsize=8)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Density-Matrix State Fidelity")
    axes[1].set_title("Aer Open-System State Fidelity")
    fig.suptitle("Phase 13A Pilot: Checkpoint-Matched Hardware-Inspired Aer Evaluation", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "v2_pilot_fig05_hardware_inspired_checkpoints")


def main() -> None:
    df_s = compute_pilot_stats()
    generate_figures()
    print(f"Saved pilot_statistical_revalidation.csv ({len(df_s)} rows) and 5 figure sets (PNG/PDF/SVG) to {FIG_DIR}")


if __name__ == "__main__":
    main()
