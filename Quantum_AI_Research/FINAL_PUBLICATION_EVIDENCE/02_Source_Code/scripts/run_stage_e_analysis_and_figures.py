"""
scripts/run_stage_e_analysis_and_figures.py
===========================================
Stage E Verification, Statistical Analysis, Confusion Matrices, 16 Publication
Figures (PDF, SVG, 300-DPI PNG), and 14 Publication Tables (CSV + LaTeX).

Strictly distinguishes:
- Banknote Authentication: untouched real-world repeated-holdout (Nadeau-Bengio)
- Two Moons & Concentric Circles: confirmatory independent synthetic
- Breast Cancer Wisconsin: exploratory historical repeated-holdout (Nadeau-Bengio + exposure disclosed)
- Validation vs. Held-Out Test splits
- Primary `objective_adaptive` (0.15, 0.10, 0.20) vs. secondary unconstrained/ablation variants
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats as st  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import load_raw_dataset, prepare_stratified_splits, preprocess_features  # noqa: E402
from src.datasets.banknote_v3_2 import prepare_banknote_v3_2_splits  # noqa: E402
from src.statistical_analysis import (  # noqa: E402
    adjust_p_values,
    cohens_dz,
    paired_bootstrap_ci,
    paired_t_test,
    rank_biserial_correlation,
    relative_reduction_pct,
    wilcoxon_test,
)

E_DIR = PROJECT_ROOT / "results_stage_e"
STAT_DIR = E_DIR / "statistics"
FIG_DIR = E_DIR / "figures"
TAB_DIR = E_DIR / "tables"
for _d in (STAT_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_tab_pair(stem: str, df: pd.DataFrame, caption: str) -> None:
    df.to_csv(TAB_DIR / f"{stem}.csv", index=False)
    tex = f"% Stage E Verified Publication Table ({stem})\n% {caption}\n" + df.to_latex(index=False, float_format="%.4f", escape=True)
    (TAB_DIR / f"{stem}.tex").write_text(tex, encoding="utf-8")


def _iqr(vals: np.ndarray) -> float:
    return float(np.percentile(vals, 75) - np.percentile(vals, 25)) if len(vals) > 0 else 0.0


def verify_test_predictions() -> tuple[float, int]:
    """Recompute all candidate quantum & classical test metrics from FINAL_TEST_PREDICTIONS.csv."""
    pred_chunks = sorted((E_DIR / "pred_chunks").glob("*.csv"))
    q_recomp: list[dict[str, Any]] = []
    c_recomp: list[dict[str, Any]] = []
    total_rows = 0

    for cp in pred_chunks:
        dfp = pd.read_csv(cp)
        total_rows += len(dfp)
        if cp.name.startswith("classical"):
            for (ds, seed, mop), g in dfp.groupby(["dataset", "seed", "model_or_policy"]):
                model_name, feat_mode = str(mop).split("__", 1)
                yt = g["true_label"].to_numpy(dtype=int)
                yp = g["predicted_label"].to_numpy(dtype=int)
                p1 = g["predicted_probability"].to_numpy(dtype=float)
                p_c = np.clip(p1, 1e-12, 1.0 - 1e-12)
                loss = float(-np.mean(yt * np.log(p_c) + (1 - yt) * np.log(1.0 - p_c)))
                try:
                    auc = float(roc_auc_score(yt, p1))
                except ValueError:
                    auc = 0.5
                cm = confusion_matrix(yt, yp, labels=[0, 1])
                c_recomp.append({
                    "dataset": ds, "seed": int(seed), "feature_space": feat_mode, "model": model_name,
                    "r_acc": float(accuracy_score(yt, yp)),
                    "r_bal": float(balanced_accuracy_score(yt, yp)),
                    "r_prec": float(precision_score(yt, yp, average="macro", zero_division=0)),
                    "r_rec": float(recall_score(yt, yp, average="macro", zero_division=0)),
                    "r_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
                    "r_mcc": float(matthews_corrcoef(yt, yp)),
                    "r_auc": auc,
                    "r_loss": loss,
                    "r_tn": int(cm[0, 0]), "r_fp": int(cm[0, 1]), "r_fn": int(cm[1, 0]), "r_tp": int(cm[1, 1]),
                })
        else:
            for (ds, seed, aid, ch, p), g in dfp.groupby(["dataset", "seed", "arch_id", "noise_channel", "noise_rate"]):
                yt = g["true_label"].to_numpy(dtype=int)
                yp = g["predicted_label"].to_numpy(dtype=int)
                p1 = g["predicted_probability"].to_numpy(dtype=float)
                p_c = np.clip(p1, 1e-12, 1.0 - 1e-12)
                loss = float(-np.mean(yt * np.log(p_c) + (1 - yt) * np.log(1.0 - p_c)))
                try:
                    auc = float(roc_auc_score(yt, p1))
                except ValueError:
                    auc = 0.5
                cm = confusion_matrix(yt, yp, labels=[0, 1])
                q_recomp.append({
                    "dataset": ds, "seed": int(seed), "arch_id": aid, "noise_channel": ch, "noise_rate": float(p),
                    "r_acc": float(accuracy_score(yt, yp)),
                    "r_bal": float(balanced_accuracy_score(yt, yp)),
                    "r_prec": float(precision_score(yt, yp, average="macro", zero_division=0)),
                    "r_rec": float(recall_score(yt, yp, average="macro", zero_division=0)),
                    "r_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
                    "r_mcc": float(matthews_corrcoef(yt, yp)),
                    "r_auc": auc,
                    "r_loss": loss,
                    "r_tn": int(cm[0, 0]), "r_fp": int(cm[0, 1]), "r_fn": int(cm[1, 0]), "r_tp": int(cm[1, 1]),
                })

    df_q_orig = pd.read_csv(E_DIR / "stage_e_candidate_test_results.csv")
    df_c_orig = pd.read_csv(PROJECT_ROOT / "FINAL_CLASSICAL_BASELINE_RESULTS.csv")
    mq = pd.DataFrame(q_recomp).merge(df_q_orig, on=["dataset", "seed", "arch_id", "noise_channel", "noise_rate"])
    mc = pd.DataFrame(c_recomp).merge(df_c_orig, on=["dataset", "seed", "feature_space", "model"])
    assert len(mq) == len(df_q_orig) and len(mc) == len(df_c_orig)

    pairs = [
        ("r_acc", "test_accuracy"), ("r_bal", "test_balanced_accuracy"),
        ("r_prec", "test_precision"), ("r_rec", "test_recall"),
        ("r_f1", "test_macro_f1"), ("r_mcc", "test_mcc"),
        ("r_auc", "test_roc_auc"), ("r_loss", "test_classification_loss"),
        ("r_tn", "test_tn"), ("r_fp", "test_fp"), ("r_fn", "test_fn"), ("r_tp", "test_tp"),
    ]
    max_disc = 0.0
    for df_m in (mq, mc):
        diffs = [np.abs(df_m[a] - df_m[b]) for a, b in pairs]
        df_m["max_abs_discrepancy"] = np.max(np.column_stack(diffs), axis=1)
        max_disc = max(max_disc, float(df_m["max_abs_discrepancy"].max()))
    mq.to_csv(E_DIR / "stage_e_independent_metric_verification.csv", index=False)
    return max_disc, total_rows


def compute_stage_e_statistics() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_pol = pd.read_csv(E_DIR / "stage_e_policy_test_results.csv")
    df_c = pd.read_csv(PROJECT_ROOT / "FINAL_CLASSICAL_BASELINE_RESULTS.csv")

    c_sum = (
        df_c.groupby(["dataset", "statistical_regime", "feature_space", "model"])
        .agg(
            n_seeds=("seed", "count"),
            trainable_parameters=("trainable_parameters", "first"),
            tuning_budget=("tuning_budget", "first"),
            val_f1_mean=("stage_a_val_macro_f1", "mean"),
            test_f1_mean=("test_macro_f1", "mean"),
            test_f1_std=("test_macro_f1", "std"),
            test_f1_median=("test_macro_f1", "median"),
            test_f1_iqr=("test_macro_f1", lambda s: _iqr(s.to_numpy(dtype=float))),
            test_bal_acc_mean=("test_balanced_accuracy", "mean"),
            test_mcc_mean=("test_mcc", "mean"),
            test_roc_auc_mean=("test_roc_auc", "mean"),
            test_loss_mean=("test_classification_loss", "mean"),
            test_infer_time_mean_s=("test_infer_time_s", "mean"),
        )
        .reset_index()
    )
    c_sum.to_csv(STAT_DIR / "stage_e_classical_summary.csv", index=False)

    desc_rows = []
    for (ds, reg, p, pol, tier), grp in df_pol.groupby(["dataset", "statistical_regime", "noise_rate", "policy", "comparison_tier"]):
        f1s = grp["test_macro_f1"].to_numpy(dtype=float)
        bals = grp["test_balanced_accuracy"].to_numpy(dtype=float)
        desc_rows.append({
            "dataset": ds,
            "statistical_regime": reg,
            "noise_rate": float(p),
            "policy": pol,
            "comparison_tier": tier,
            "n_seeds": int(len(f1s)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s, ddof=1)),
            "f1_median": float(np.median(f1s)),
            "f1_iqr": _iqr(f1s),
            "bal_acc_mean": float(np.mean(bals)),
            "bal_acc_std": float(np.std(bals, ddof=1)),
            "mcc_mean": float(grp["test_mcc"].mean()),
            "roc_auc_mean": float(grp["test_roc_auc"].mean()),
            "loss_mean": float(grp["test_classification_loss"].mean()),
            "cnot_mean": float(grp["cnot_gates"].mean()),
            "depth_mean": float(grp["circuit_depth"].mean()),
            "infer_time_median_s": float(grp["test_infer_time_s"].median()),
        })
    desc_df = pd.DataFrame(desc_rows)
    desc_df.to_csv(STAT_DIR / "stage_e_descriptive_stats.csv", index=False)

    nb_ratio_map = {
        "moons": 0.0,
        "circles": 0.0,
        "breast_cancer": 114.0 / 341.0,
        "banknote_authentication": 270.0 / 808.0,
    }
    comp_policies = [
        "objective_adaptive",
        "budget_constrained_val",
        "unconstrained_val_tuned",
        "noise_unaware",
        "rule_based",
        "global_best_fixed",
        "NonEntanglingDRQ_Best",
    ]
    stat_rows = []
    for ds, g_ds in df_pol.groupby("dataset"):
        reg_name = str(g_ds["statistical_regime"].iloc[0])
        ratio = nb_ratio_map[str(ds)]
        for p in sorted(g_ds["noise_rate"].unique()):
            base_g = g_ds[(g_ds["noise_rate"] == p) & (g_ds["policy"] == "FixedDRQ_L4")].sort_values("seed")
            y_base = base_g["test_macro_f1"].to_numpy(dtype=float)
            c_base = base_g["cnot_gates"].to_numpy(dtype=float)
            for pol in comp_policies:
                pol_g = g_ds[(g_ds["noise_rate"] == p) & (g_ds["policy"] == pol)].sort_values("seed")
                y_pol = pol_g["test_macro_f1"].to_numpy(dtype=float)
                c_pol = pol_g["cnot_gates"].to_numpy(dtype=float)
                diff = y_pol - y_base
                n = len(diff)
                var_d = float(np.var(diff, ddof=1)) if n > 1 else 0.0
                se_nb = math.sqrt((1.0 / n + ratio) * max(var_d, 1e-18))
                t_nb = float(np.mean(diff) / se_nb)
                p_nb = float(2.0 * st.t.sf(abs(t_nb), df=n - 1)) if var_d > 1e-15 else 1.0

                ci_f1 = paired_bootstrap_ci(y_pol, y_base, n_bootstraps=10000, seed=42)
                ci_cx = paired_bootstrap_ci(c_base, c_pol, n_bootstraps=10000, seed=42)
                w_res = wilcoxon_test(y_pol, y_base)
                t_res = paired_t_test(y_pol, y_base)
                stat_rows.append({
                    "dataset": ds,
                    "statistical_regime": reg_name,
                    "comparison_tier": str(pol_g["comparison_tier"].iloc[0]),
                    "noise_rate": float(p),
                    "policy": pol,
                    "baseline": "FixedDRQ_L4",
                    "n_pairs": n,
                    "mean_f1_policy": float(np.mean(y_pol)),
                    "std_f1_policy": float(np.std(y_pol, ddof=1)),
                    "mean_f1_baseline": float(np.mean(y_base)),
                    "mean_f1_diff": float(np.mean(diff)),
                    "f1_diff_ci95_low": float(ci_f1["ci_lower"]),
                    "f1_diff_ci95_high": float(ci_f1["ci_upper"]),
                    "cnot_saved_mean": float(np.mean(c_base - c_pol)),
                    "cnot_reduction_pct": relative_reduction_pct(float(np.mean(c_base)), float(np.mean(c_pol))),
                    "cnot_saved_ci95_low": float(ci_cx["ci_lower"]),
                    "cnot_saved_ci95_high": float(ci_cx["ci_upper"]),
                    "cohens_dz": cohens_dz(y_pol, y_base),
                    "rank_biserial_r": rank_biserial_correlation(y_pol, y_base),
                    "wilcoxon_p_raw": float(w_res["p_value"]),
                    "paired_t_p_raw": float(t_res["p_value"]),
                    "nb_variance_factor": float(1.0 / n + ratio),
                    "nadeau_bengio_t": t_nb,
                    "nadeau_bengio_p_raw": p_nb,
                })

    stat_df = pd.DataFrame(stat_rows)
    stat_df["wilcoxon_p_holm"] = np.nan
    stat_df["wilcoxon_p_fdr_bh"] = np.nan
    stat_df["nb_p_holm"] = np.nan
    for _, idx in stat_df.groupby(["dataset", "policy"]).groups.items():
        idxs = sorted(idx)
        stat_df.loc[idxs, "wilcoxon_p_holm"] = adjust_p_values(stat_df.loc[idxs, "wilcoxon_p_raw"].to_list(), method="holm")
        stat_df.loc[idxs, "wilcoxon_p_fdr_bh"] = adjust_p_values(stat_df.loc[idxs, "wilcoxon_p_raw"].to_list(), method="fdr_bh")
        stat_df.loc[idxs, "nb_p_holm"] = adjust_p_values(stat_df.loc[idxs, "nadeau_bengio_p_raw"].to_list(), method="holm")
    stat_df.to_csv(STAT_DIR / "stage_e_statistical_analysis.csv", index=False)

    # ObjectiveAdaptive vs RuleBased
    rb_rows = []
    for ds, g_ds in df_pol.groupby("dataset"):
        reg_name = str(g_ds["statistical_regime"].iloc[0])
        ratio = nb_ratio_map[str(ds)]
        for p in sorted(g_ds["noise_rate"].unique()):
            oa = g_ds[(g_ds["noise_rate"] == p) & (g_ds["policy"] == "objective_adaptive")].sort_values("seed")["test_macro_f1"].to_numpy(dtype=float)
            rb = g_ds[(g_ds["noise_rate"] == p) & (g_ds["policy"] == "rule_based")].sort_values("seed")["test_macro_f1"].to_numpy(dtype=float)
            diff = oa - rb
            var_d = float(np.var(diff, ddof=1))
            se_nb = math.sqrt((1.0 / len(diff) + ratio) * max(var_d, 1e-18))
            p_nb = float(2.0 * st.t.sf(abs(float(np.mean(diff)) / se_nb), df=len(diff) - 1)) if var_d > 1e-15 else 1.0
            ci = paired_bootstrap_ci(oa, rb, n_bootstraps=10000, seed=42)
            w = wilcoxon_test(oa, rb)
            rb_rows.append({
                "dataset": ds,
                "statistical_regime": reg_name,
                "noise_rate": float(p),
                "oa_f1": float(np.mean(oa)),
                "rb_f1": float(np.mean(rb)),
                "mean_diff": float(np.mean(diff)),
                "ci_low": float(ci["ci_lower"]),
                "ci_high": float(ci["ci_upper"]),
                "wilcoxon_p_raw": float(w["p_value"]),
                "nadeau_bengio_p_raw": p_nb,
            })
    rb_df = pd.DataFrame(rb_rows)
    rb_df["wilcoxon_p_holm"] = np.nan
    rb_df["nb_p_holm"] = np.nan
    for _, idx in rb_df.groupby("dataset").groups.items():
        idxs = sorted(idx)
        rb_df.loc[idxs, "wilcoxon_p_holm"] = adjust_p_values(rb_df.loc[idxs, "wilcoxon_p_raw"].to_list(), method="holm")
        rb_df.loc[idxs, "nb_p_holm"] = adjust_p_values(rb_df.loc[idxs, "nadeau_bengio_p_raw"].to_list(), method="holm")
    rb_df.to_csv(STAT_DIR / "stage_e_stat_vs_rule_based.csv", index=False)

    # Validation vs Held-Out Test Comparison
    v_desc = pd.read_csv(PROJECT_ROOT / "results_v3_2" / "statistics" / "v3_2_descriptive_stats.csv")
    vt = v_desc[["dataset", "noise_rate", "policy", "f1_mean", "cnot_mean"]].rename(columns={"f1_mean": "val_f1_mean", "cnot_mean": "val_cnot_mean"}).merge(
        desc_df[["dataset", "statistical_regime", "noise_rate", "policy", "comparison_tier", "f1_mean", "f1_std", "cnot_mean"]],
        on=["dataset", "noise_rate", "policy"],
    ).rename(columns={"f1_mean": "test_f1_mean", "f1_std": "test_f1_std", "cnot_mean": "test_cnot_mean"})
    vt["test_minus_val_f1"] = vt["test_f1_mean"] - vt["val_f1_mean"]
    vt.to_csv(STAT_DIR / "stage_e_val_vs_test_comparison.csv", index=False)

    return c_sum, desc_df, stat_df, rb_df, vt


def generate_conceptual_figs_01_to_05() -> None:
    # Fig 01: Overall System Architecture
    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    boxes = [
        (0.25, 1.5, 2.0, 1.5, "#e8f1fa", "#1f77b4", "1. Data Ingestion &\nFold-Local Prep\n(Train-only Scaler/PCA\n60/20/20 Stratified)"),
        (2.65, 1.5, 2.2, 1.5, "#fff4e6", "#ff7f0e", "2. Candidate Pool\nClean Statevector\nTraining (480 Ckpts)\n4 Datasets × 10 Seeds"),
        (5.25, 1.5, 2.2, 1.5, "#edf7ed", "#2ca02c", "3. Noisy Mixed-State\nValidation & Offline\nBell Parity Audit\n(X_test Strictly Locked)"),
        (7.85, 1.5, 2.0, 1.5, "#f3e8ff", "#9467bd", "4. Frozen Controller\nBudget Filter +\nMin J(a; ρ_p)\n(λ: 0.15, 0.10, 0.20)"),
        (10.25, 1.5, 1.7, 1.5, "#fdeaea", "#d62728", "5. One-Time\nStage E Test\n(480 Frozen Ckpts\n+ Pipeline Classical)"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.12", facecolor=fc, edgecolor=ec, lw=1.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.3, fontweight="bold")
    for x1, x2 in [(2.35, 2.60), (4.95, 5.20), (7.55, 7.80), (9.95, 10.20)]:
        ax.annotate("", xy=(x2, 2.25), xytext=(x1, 2.25), arrowprops={"arrowstyle": "->", "lw": 1.8, "color": "#333333"})
    ax.text(6.1, 0.52, "Canonical Accounting (v2.0-canonical-dag): Qubits ≤ 4 | ASAP DAG Depth ≤ 35 | CNOT ≤ 24 | Gates ≤ 100 | Params ≤ 80 | Zero Post-Validation Tuning",
            ha="center", va="center", fontsize=8.3, bbox={"boxstyle": "round", "facecolor": "#f5f5f5", "edgecolor": "#bbbbbb"})
    ax.set_title("Figure 01: Overall NA-ADR-HQNN System Architecture (Pre-Test Freeze & Stage E Held-Out Protocol v3.2)", fontweight="bold", fontsize=11)
    _save_fig(fig, "fig01_overall_system_architecture")

    # Fig 02: Data Re-Uploading Circuit Schematic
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
            ax.add_patch(mpatches.FancyBboxPatch((bx, y - 0.25), 1.1, 0.5, boxstyle="round,pad=0.03", facecolor=col, edgecolor="#1f77b4", zorder=2))
            ax.text(bx + 0.55, y, lbl, ha="center", va="center", fontsize=7.2)
        ax.add_patch(mpatches.FancyBboxPatch((10.5, y - 0.22), 0.75, 0.44, boxstyle="round,pad=0.03", facecolor="#fee2e2", edgecolor="#dc2626", zorder=2))
        ax.text(10.875, y, "⟨Zᵢ⟩", ha="center", va="center", fontsize=8, fontweight="bold")
    for bx_c in [5.5, 10.1]:
        for q in range(3):
            y1, y2, xc = 3.2 - q * 0.85, 3.2 - (q + 1) * 0.85, bx_c + q * 0.25
            ax.plot([xc, xc], [y1, y2], color="#111111", lw=1.4, zorder=3)
            ax.scatter([xc], [y1], s=25, color="#111111", zorder=4)
            ax.add_patch(mpatches.Circle((xc, y2), 0.11, facecolor="white", edgecolor="#111111", lw=1.4, zorder=4))
            ax.plot([xc - 0.08, xc + 0.08], [y2, y2], color="#111111", lw=1.2, zorder=5)
            ax.plot([xc, xc], [y2 - 0.08, y2 + 0.08], color="#111111", lw=1.2, zorder=5)
    ax.text(3.35, 3.85, "Re-Uploading Block ℓ = 1", ha="center", fontsize=9, fontweight="bold", color="#1f77b4")
    ax.text(8.5, 3.85, "··· Block L (L ∈ {1,2,4,6})", ha="center", fontsize=9, fontweight="bold", color="#1f77b4")
    ax.text(6.0, 0.05, "Readout & BCE Classification:  η(x) = κ · ( Σᵢ w̃ᵢ ⟨Zᵢ⟩ + b ),   P(y=1|x) = σ(η(x))",
            ha="center", fontsize=8.8, bbox={"boxstyle": "round", "facecolor": "#fef2f2", "edgecolor": "#dc2626"})
    ax.set_title("Figure 02: Quantum Data Re-Uploading Parameterized Circuit & Multi-Qubit Ensemble Readout", fontweight="bold", fontsize=10.5)
    _save_fig(fig, "fig02_quantum_data_reuploading_circuit")

    # Fig 03: Entanglement Topologies
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    specs = [("None (0 CX/blk | 4q Depth = 3L)", "none"), ("Linear (3 CX/blk | 4q Depth = 1+5L)", "linear"), ("Circular (4 CX/blk | 4q Depth = 7L)", "circular")]
    for ax, (title, ent) in zip(axes, specs, strict=True):
        ax.set_xlim(0, 4.6)
        ax.set_ylim(-0.3, 3.6)
        ax.axis("off")
        for q in range(4):
            y = 2.9 - q * 0.85
            ax.plot([0.4, 4.3], [y, y], color="#333333", lw=1.2)
            ax.text(0.32, y, f"q{q}", ha="right", va="center", fontsize=8.5, fontweight="bold")
            ax.add_patch(mpatches.FancyBboxPatch((0.55, y - 0.22), 1.0, 0.44, boxstyle="round,pad=0.02", facecolor="#dbeafe", edgecolor="#1f77b4"))
            ax.text(1.05, y, "RX·RY·RZ", ha="center", va="center", fontsize=7.5)
        if ent in ("linear", "circular"):
            pairs = [(0, 1), (1, 2), (2, 3)] + ([(3, 0)] if ent == "circular" else [])
            for step, (c, t) in enumerate(pairs):
                xc, yc, yt = 2.0 + step * 0.55, 2.9 - c * 0.85, 2.9 - t * 0.85
                col = "#dc2626" if (c == 3 and t == 0) else "#111111"
                ax.plot([xc, xc], [yc, yt], color=col, lw=1.5)
                ax.scatter([xc], [yc], s=30, color=col, zorder=4)
                ax.add_patch(mpatches.Circle((xc, yt), 0.11, facecolor="white", edgecolor=col, lw=1.5, zorder=4))
        else:
            ax.text(2.8, 1.6, "No 2Q CNOTs\n(Noise Decoupled)", ha="center", va="center", fontsize=8.5, color="#555555", style="italic")
        ax.set_title(title, fontsize=8.5, fontweight="bold")
    fig.suptitle("Figure 03: Entanglement Topologies Inside One Re-Uploading Block (Verified Canonical Accounting)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig03_entanglement_topology_comparison")

    # Fig 04: Algorithm Flowchart (Protocol v3.2 clean comparators)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    nodes = [
        (0.5, 3.8, 2.6, 0.9, "#e8f1fa", "#1f77b4", "Input Candidate Pool A (12 archs)\n+ ResourceBudget B\n(D≤35, G_2Q≤24, P≤80, n_q≤4)"),
        (3.8, 3.8, 2.5, 0.9, "#fef3c7", "#d97706", "Filter Feasible Subset A_feas\n(Excludes 4q L6_circular:\nDAG Depth = 42 > 35)"),
        (7.0, 3.8, 2.5, 0.9, "#edf7ed", "#15803d", "Retrieve Clean Loss L_val(a; 0)\n& Evaluate Kraus Noisy\nValidation Loss L_val(a; ρ_p)"),
        (2.0, 1.8, 2.7, 1.0, "#f3e8ff", "#7e22ce", "Compute Normalized Terms\nG_norm, D_norm & Relative Loss\nL_rob = |L_val(p)-L_val(0)| / (|L_val(0)|+ε)"),
        (5.6, 1.8, 3.3, 1.0, "#fee2e2", "#b91c1c", "Minimize Scalar Objective J(a; ρ_p):\nJ = L_val(p) + 0.15 G_norm + 0.10 D_norm + 0.20 L_rob\nFrozen Before Stage E Test Unlock → a*(p)"),
    ]
    for x, y, w, h, fc, ec, txt in nodes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, lw=1.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.9, fontweight="bold")
    for (x1, y1, x2, y2) in [(3.2, 4.25, 3.72, 4.25), (6.4, 4.25, 6.92, 4.25), (8.25, 3.72, 3.35, 2.88), (4.8, 2.3, 5.52, 2.3)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#222222"})
    ax.text(5.0, 0.65, "Primary: FixedDRQ_L1..L6, NonEntanglingDRQ_Best, global_best_fixed, noise_unaware, rule_based, objective_adaptive | Secondary: budget_constrained_val, unconstrained_val_tuned | Bell Probe: estimated_rule_based",
            ha="center", fontsize=7.2, bbox={"boxstyle": "round", "facecolor": "#f3f4f6", "edgecolor": "#9ca3af"})
    ax.set_title("Figure 04: Resource-Aware Multi-Objective Architecture Selection Algorithm (controller.py, Protocol v3.2)", fontweight="bold", fontsize=10.3)
    _save_fig(fig, "fig04_architecture_selection_algorithm")

    # Fig 05: Dataset Feature Distributions across all 4 Benchmarks (Train+Val vs Held-Out Test)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2))
    bn_pack = prepare_banknote_v3_2_splits(seed=42, allow_test=True)
    X_bn_tv = np.vstack([bn_pack["quantum_angles"]["train"][0], bn_pack["quantum_angles"]["val"][0]])
    y_bn_tv = np.concatenate([bn_pack["quantum_angles"]["train"][1], bn_pack["quantum_angles"]["val"][1]])
    X_bn_te, y_bn_te = bn_pack["quantum_angles"]["test"]

    panels = [
        ("banknote_authentication", "Banknote Authentication (Untouched Real, 4D→Angle[0,1])\nTrain+Val=1078, Held-Out Test=270 (seed=42)", X_bn_tv, y_bn_tv, X_bn_te, y_bn_te),
    ]
    for ds, nq, ttl in [
        ("moons", 2, "Two Moons (Confirmatory Synthetic, N=200)\nTrain+Val=160, Held-Out Test=40 (seed=42)"),
        ("circles", 2, "Concentric Circles (Confirmatory Synthetic, N=200)\nTrain+Val=160, Held-Out Test=40 (seed=42)"),
        ("breast_cancer", 4, "Breast Cancer (Exploratory Historical PCA-2, N=569)\nTrain+Val=455, Held-Out Test=114 (seed=42)"),
    ]:
        Xr, yr, _ = load_raw_dataset(ds, seed=42)
        pr = preprocess_features(prepare_stratified_splits(Xr, yr, 0.60, 0.20, 0.20, seed=42), n_components=nq)
        panels.append((
            ds, ttl,
            np.vstack([pr["reduced"]["train"], pr["reduced"]["val"]]),
            np.concatenate([pr["labels"]["train"], pr["labels"]["val"]]),
            pr["reduced"]["test"],
            pr["labels"]["test"],
        ))

    for ax, (_, ttl, Xtv, ytv, Xte, yte) in zip(axes.ravel(), panels, strict=True):
        for cls_v, col, lbl in [(0, "#1f77b4", "Class 0 (Train/Val)"), (1, "#d62728", "Class 1 (Train/Val)")]:
            m = ytv == cls_v
            ax.scatter(Xtv[m, 0], Xtv[m, 1], s=18, alpha=0.55, color=col, label=lbl)
        for cls_v, col, lbl in [(0, "#0b3c70", "Class 0 (Held-Out Test)"), (1, "#8c1010", "Class 1 (Held-Out Test)")]:
            m = yte == cls_v
            ax.scatter(Xte[m, 0], Xte[m, 1], s=32, marker="^", edgecolor="black", linewidths=0.4, color=col, label=lbl)
        ax.set_title(ttl, fontsize=9, fontweight="bold")
        ax.set_xlabel("Encoded Feature 0 [0, π]")
        ax.set_ylabel("Encoded Feature 1 [0, π]")
        ax.legend(fontsize=6.8)
        ax.grid(True, alpha=0.25)
    fig.suptitle("Figure 05: All 4 Benchmark Distributions Showing Train/Validation vs. Held-Out Test Partitions (seed=42)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig05_dataset_distributions")


def generate_empirical_figs_and_tables(
    c_sum: pd.DataFrame,
    desc_df: pd.DataFrame,
    stat_df: pd.DataFrame,
    rb_df: pd.DataFrame,
    vt: pd.DataFrame,
) -> None:
    df_c = pd.read_csv(PROJECT_ROOT / "FINAL_CLASSICAL_BASELINE_RESULTS.csv")
    df_pol = pd.read_csv(E_DIR / "stage_e_policy_test_results.csv")
    df_cand = pd.read_csv(E_DIR / "stage_e_candidate_test_results.csv")
    df_ab = pd.read_csv(E_DIR / "stage_e_ablation_test_results.csv")
    df_nc = pd.read_csv(E_DIR / "stage_e_noise_channels_test_results.csv")
    df_hw = pd.read_csv(E_DIR / "stage_e_hardware_inspired_test.csv")
    res_df = pd.read_csv(PROJECT_ROOT / "FINAL_RESOURCE_ANALYSIS.csv")

    # Tables 01-13
    t01 = pd.DataFrame([
        {"dataset": "banknote_authentication", "source": "UCI ID 267 (CC BY 4.0)", "raw_rows": 1372, "dedup_rows": 1348, "raw_features": 4, "n_qubits": 4, "train": 808, "val": 270, "test": 270, "regime": "untouched_fixed_corpus_repeated_holdout", "historical_exposure": "Zero"},
        {"dataset": "moons", "source": "sklearn.datasets.make_moons", "raw_rows": 200, "dedup_rows": 200, "raw_features": 2, "n_qubits": 2, "train": 120, "val": 40, "test": 40, "regime": "confirmatory_independent_synthetic", "historical_exposure": "Zero (0/60)"},
        {"dataset": "circles", "source": "sklearn.datasets.make_circles", "raw_rows": 200, "dedup_rows": 200, "raw_features": 2, "n_qubits": 2, "train": 120, "val": 40, "test": 40, "regime": "confirmatory_independent_synthetic", "historical_exposure": "Zero test overlap (0/60)"},
        {"dataset": "breast_cancer", "source": "sklearn.datasets.load_breast_cancer", "raw_rows": 569, "dedup_rows": 569, "raw_features": 30, "n_qubits": 4, "train": 341, "val": 114, "test": 114, "regime": "exploratory_historical_fixed_corpus", "historical_exposure": "seed=42: 50/114 (43.86%); others: 13-25/114"},
    ])
    _write_tab_pair("tab01_final_dataset_characteristics", t01, "All 4 Protocol v3.2 dataset specifications, split sizes, and provenance.")

    t02 = pd.DataFrame([
        {"parameter": "Random Seeds (n=10)", "value": "42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512"},
        {"parameter": "Candidate Depths & Entanglement", "value": "depths=[1,2,4,6], entanglement=[none,linear,circular] (480 ckpts)"},
        {"parameter": "Hard Budget Constraints", "value": "max_qubits=4, max_depth=35, max_cnot=24, max_gates=100, max_params=80"},
        {"parameter": "Frozen Objective Penalties", "value": "lambda_g=0.15, lambda_d=0.10, lambda_r=0.20 (unmodified in Stage E)"},
        {"parameter": "Depolarizing Noise Grid", "value": "[0.000, 0.001, 0.005, 0.010, 0.020, 0.050]"},
        {"parameter": "Extra Noise Channels", "value": "amplitude_damping, phase_damping, bit_flip at [0.005, 0.020, 0.050]"},
        {"parameter": "Classical Pipelines (Stage A)", "value": "Fold-local Pipeline + 20 Optuna trials x 5-fold inner CV"},
        {"parameter": "Aer Hardware-Inspired Params", "value": "T1=50us, T2=70us, 1q=35ns, CX=300ns, p_cx=0.010, ro=0.015 (NOT live QPU)"},
    ])
    _write_tab_pair("tab02_final_experimental_configurations", t02, "Frozen Protocol v3.2 & Stage E experimental parameters.")

    t03 = pd.read_csv(PROJECT_ROOT / "results_v3_1" / "tables" / "tab03_candidate_quantum_architectures.csv")
    _write_tab_pair("tab03_final_candidate_quantum_architectures", t03, "Canonical ASAP DAG depth and gate/parameter counts across 2q and 4q candidates.")
    _write_tab_pair("tab04_final_classical_baselines", c_sum, "Final held-out test metrics across 350 frozen Stage A classical Pipeline models (n=10).")
    q_base_pols = ["FixedDRQ_L1", "FixedDRQ_L2", "FixedDRQ_L4", "FixedDRQ_L6", "NonEntanglingDRQ_Best", "global_best_fixed", "noise_unaware", "rule_based"]
    _write_tab_pair("tab05_final_quantum_baselines", desc_df[desc_df["policy"].isin(q_base_pols)], "Final held-out test quantum baselines across 4 benchmarks (n=10).")
    ad_pols = ["objective_adaptive", "FixedDRQ_L4", "rule_based", "budget_constrained_val", "unconstrained_val_tuned"]
    _write_tab_pair("tab06_final_adaptive_and_secondary_models", desc_df[desc_df["policy"].isin(ad_pols)], "Final held-out test comparison: primary objective_adaptive vs baselines & secondary variants.")

    nc_sum = df_nc.groupby(["noise_channel", "dataset", "statistical_regime", "noise_rate", "policy", "comparison_tier"])[["test_macro_f1", "cnot_gates", "circuit_depth"]].mean().reset_index()
    _write_tab_pair("tab07_final_noise_channels_test", nc_sum, "Final held-out multi-channel test robustness including Bell-probe estimated_rule_based.")
    _write_tab_pair("tab08_final_resource_analysis", res_df, "Final held-out test circuit resource consumption across policies.")
    ab_sum = df_ab.groupby(["dataset", "statistical_regime", "noise_rate", "ablation_variant", "comparison_tier"])[["test_macro_f1", "cnot_gates", "circuit_depth"]].mean().reset_index()
    _write_tab_pair("tab09_final_ablation_studies_test", ab_sum, "Final held-out test penalty & constraint ablation evaluations.")
    _write_tab_pair("tab10_final_statistical_analysis", stat_df, "Stage E final held-out statistical analysis (confirmatory + Nadeau-Bengio + Holm).")
    _write_tab_pair("tab10b_final_oa_vs_rule_based", rb_df, "Stage E held-out objective_adaptive vs rule_based comparison.")

    t11_val = pd.read_csv(PROJECT_ROOT / "results_v3_2" / "tables" / "tab11_v3_2_all_datasets_overhead.csv")
    test_inf = df_pol.groupby(["dataset", "policy"])["test_infer_time_s"].median().reset_index().rename(columns={"test_infer_time_s": "heldout_test_infer_median_s"})
    t11_fin = t11_val.merge(test_inf, on=["dataset", "policy"], how="left")
    _write_tab_pair("tab11_final_computational_overhead", t11_fin, "Clean offline library training overhead vs validation/held-out test deployment inference latency.")

    df_hw["short_label"] = df_hw["model_label"].apply(lambda s: "ObjectiveAdaptive" if str(s).startswith("ObjectiveAdaptive") else str(s))
    hw_sum = df_hw.groupby(["dataset", "statistical_regime", "short_label"]).agg(
        n_seeds=("seed", "count"),
        n_test_samples=("n_test_samples", "first"),
        transpiled_depth=("transpiled_depth", "mean"),
        transpiled_cx=("transpiled_cx_count", "mean"),
        ideal_aer_f1_mean=("ideal_aer_macro_f1", "mean"),
        hw_inspired_f1_mean=("hw_inspired_macro_f1", "mean"),
        hw_inspired_f1_std=("hw_inspired_macro_f1", "std"),
        f1_retention_mean=("f1_retention_ratio", "mean"),
        state_fidelity_mean=("mean_state_fidelity", "mean"),
        state_fidelity_std=("mean_state_fidelity", "std"),
    ).reset_index()
    _write_tab_pair("tab12_final_hardware_inspired_test", hw_sum, "Stage E held-out test Qiskit Aer hardware-inspired simulation (assumed transmon params).")
    _write_tab_pair("tab13_val_vs_heldout_generalization", vt, "Validation vs Held-Out Test generalization gap across all 4 benchmarks.")

    # Empirical Figures 06-16 (2x2 across all 4 benchmarks)
    ds_order = ["banknote_authentication", "moons", "circles", "breast_cancer"]
    ds_titles = {
        "banknote_authentication": "Banknote (Untouched Real, 4q, N_test=270)",
        "moons": "Two Moons (Confirmatory Synth, 2q, N_test=40)",
        "circles": "Circles (Confirmatory Synth, 2q, N_test=40)",
        "breast_cancer": "Breast Cancer (Exploratory Historical, 4q, N_test=114)",
    }

    # Fig 06: Held-out Classical vs Quantum
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    for ax, ds in zip(axes.ravel(), ds_order, strict=True):
        c_grp = df_c[(df_c["dataset"] == ds) & (df_c["feature_space"] == "Reduced_Features")].groupby("model")["test_macro_f1"]
        q_keep = ["FixedDRQ_L2", "FixedDRQ_L4", "FixedDRQ_L6", "NonEntanglingDRQ_Best", "objective_adaptive"]
        q_grp = df_pol[(df_pol["dataset"] == ds) & (df_pol["noise_rate"] == 0.0) & (df_pol["policy"].isin(q_keep))].groupby("policy")["test_macro_f1"]
        means = pd.concat([c_grp.mean(), q_grp.mean()])
        stds = pd.concat([c_grp.std(), q_grp.std()]).fillna(0.0)
        colors = ["#808080" if "Dummy" in m else ("#1f77b4" if m in c_grp.mean().index else "#d62728") for m in means.index]
        ax.barh(means.index, means.values, xerr=stds.values, capsize=2.5, color=colors, alpha=0.9)
        ax.set_xlim(0.0, 1.09)
        ax.set_title(ds_titles[ds], fontweight="bold")
        ax.set_xlabel("Held-Out Test Macro F1 (Mean ± SD)")
        for i, v in enumerate(means.values):
            ax.text(min(v + 0.015, 1.01), i, f"{v:.3f}", va="center", fontsize=7.5)
    fig.suptitle("Figure 06 (Stage E Final): Classical Pipeline Baselines vs. Quantum DRQ on Held-Out Test Splits (p=0.0, n=10)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig06_final_classical_vs_quantum")

    # Fig 07 & 08: Test Macro F1 & Balanced Accuracy vs Noise
    pol_traj = ["FixedDRQ_L4", "NonEntanglingDRQ_Best", "global_best_fixed", "noise_unaware", "rule_based", "budget_constrained_val", "objective_adaptive"]
    for fnum, met, ylab, stem in [
        ("07", "test_macro_f1", "Held-Out Test Macro F1 (Mean ± SD)", "fig07_final_macro_f1_vs_noise"),
        ("08", "test_balanced_accuracy", "Held-Out Test Balanced Accuracy (Mean ± SD)", "fig08_final_balanced_accuracy_vs_noise"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))
        for ax, ds in zip(axes.ravel(), ds_order, strict=True):
            sub = df_pol[(df_pol["dataset"] == ds) & (df_pol["policy"].isin(pol_traj))]
            gm = sub.groupby(["policy", "noise_rate"])[met].mean().unstack(0)
            gs = sub.groupby(["policy", "noise_rate"])[met].std().unstack(0).fillna(0.0)
            for pol in pol_traj:
                if pol in gm.columns:
                    ls = "--" if pol == "budget_constrained_val" else "-"
                    ax.errorbar(gm.index, gm[pol], yerr=gs[pol], marker="o", linestyle=ls, capsize=2.5, lw=1.7, label=pol + (" [sec]" if pol == "budget_constrained_val" else ""))
            ax.set_title(ds_titles[ds], fontweight="bold")
            ax.set_xlabel("Depolarizing Noise Rate p")
            ax.set_ylabel(ylab)
            ax.set_ylim(0.55, 1.02)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6.8)
        fig.suptitle(f"Figure {fnum} (Stage E Final): {ylab.split(' (')[0]} vs. Depolarizing Noise (Held-Out Test Splits, n=10)", fontweight="bold")
        fig.tight_layout()
        _save_fig(fig, stem)

    # Fig 09 & 10: Depth & CNOT Count vs Noise
    p_res = ["FixedDRQ_L4", "noise_unaware", "rule_based", "budget_constrained_val", "unconstrained_val_tuned", "objective_adaptive"]
    for fnum, met, ylab, stem in [
        ("09", "circuit_depth", "Mean Selected Canonical ASAP Depth", "fig09_final_selected_depth_vs_noise"),
        ("10", "cnot_gates", "Mean Selected Two-Qubit CNOT Gates", "fig10_final_cnot_count_comparison"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8))
        for ax, ds in zip(axes.ravel(), ds_order, strict=True):
            gm = df_pol[(df_pol["dataset"] == ds) & (df_pol["policy"].isin(p_res))].groupby(["policy", "noise_rate"])[met].mean().unstack(0)
            for pol in p_res:
                if pol in gm.columns:
                    ax.plot(gm.index, gm[pol], marker="s", lw=1.8, label=pol)
            ax.set_title(ds_titles[ds], fontweight="bold")
            ax.set_xlabel("Depolarizing Noise Rate p")
            ax.set_ylabel(ylab)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle(f"Figure {fnum} (Stage E Final): {ylab} Across Frozen Validation Policies", fontweight="bold")
        fig.tight_layout()
        _save_fig(fig, stem)

    # Fig 11: Held-Out Test Pareto Frontier at p=0.050
    pareto_pols = ["FixedDRQ_L1", "FixedDRQ_L2", "FixedDRQ_L4", "FixedDRQ_L6", "NonEntanglingDRQ_Best", "rule_based", "noise_unaware", "budget_constrained_val", "objective_adaptive"]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))
    for ax, ds in zip(axes.ravel(), ds_order, strict=True):
        sub_c = df_cand[(df_cand["dataset"] == ds) & (df_cand["noise_rate"] == 0.050)].groupby("arch_id")[["cnot_gates", "test_macro_f1"]].mean()
        ax.scatter(sub_c["cnot_gates"], sub_c["test_macro_f1"], s=50, color="#9ca3af", label="Candidate Pool (12 archs)")
        sub_p = df_pol[(df_pol["dataset"] == ds) & (df_pol["noise_rate"] == 0.050) & (df_pol["policy"].isin(pareto_pols))].groupby("policy")[["cnot_gates", "test_macro_f1"]].mean()
        for pol, r_p in sub_p.iterrows():
            col = "#d62728" if pol == "objective_adaptive" else ("#ff7f0e" if pol == "budget_constrained_val" else "#1f77b4")
            mk = "*" if pol == "objective_adaptive" else "o"
            ax.scatter(r_p["cnot_gates"], r_p["test_macro_f1"], s=140 if pol == "objective_adaptive" else 70, marker=mk, color=col, zorder=5)
            ax.annotate(pol, (r_p["cnot_gates"], r_p["test_macro_f1"]), textcoords="offset points", xytext=(4, 4), fontsize=6.8)
        ax.set_title(ds_titles[ds], fontweight="bold")
        ax.set_xlabel("Two-Qubit CNOT Gates (p = 0.050)")
        ax.set_ylabel("Held-Out Test Macro F1")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Figure 11 (Stage E Final): Held-Out Test Performance-Resource Pareto Frontier at p = 0.050", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig11_final_pareto_frontier")

    # Fig 12: Penalty Ablations (p=0.050) & Multi-Channel Robustness (p=0.050)
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2))
    ab_sub = df_ab[df_ab["noise_rate"] == 0.050].groupby(["dataset", "ablation_variant"])["test_macro_f1"].mean().unstack(0)
    ab_sub.plot(kind="barh", ax=axes[0])
    axes[0].set_xlim(0.65, 1.02)
    axes[0].set_xlabel("Held-Out Test Macro F1 (p = 0.050, n=10)")
    axes[0].set_title("Penalty & Constraint Ablations (Held-Out Test)")
    axes[0].grid(True, axis="x", alpha=0.3)

    nc_sub = df_nc[(df_nc["noise_rate"] == 0.050) & (df_nc["policy"].isin(["FixedDRQ_L4", "objective_adaptive", "budget_constrained_val", "rule_based", "estimated_rule_based"]))].groupby(["noise_channel", "policy"])["test_macro_f1"].mean().unstack(1)
    nc_sub.plot(kind="bar", ax=axes[1])
    axes[1].set_ylim(0.65, 1.02)
    axes[1].set_ylabel("Held-Out Test Macro F1 (p = 0.050, n=10)")
    axes[1].set_title("Multi-Channel Test Robustness (Bell Probe vs. Known-p)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.suptitle("Figure 12 (Stage E Final): Penalty Ablations & Multi-Channel Held-Out Test Robustness", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig12_final_ablation_and_multichannel")

    # Fig 13: Paired Differences Forest Plot (Held-out Test)
    sub_f = stat_df[stat_df["policy"] == "objective_adaptive"].copy()
    sub_f["label"] = sub_f["dataset"] + " | p=" + sub_f["noise_rate"].map(lambda v: f"{v:.3f}")
    y_pos = np.arange(len(sub_f))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.6), sharey=True)
    axes[0].axvline(0.0, color="black", linestyle="--", lw=1)
    axes[0].errorbar(
        sub_f["mean_f1_diff"], y_pos,
        xerr=[sub_f["mean_f1_diff"] - sub_f["f1_diff_ci95_low"], sub_f["f1_diff_ci95_high"] - sub_f["mean_f1_diff"]],
        fmt="o", capsize=3, color="#1f77b4",
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(sub_f["label"], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Held-Out Test Δ Macro F1 (objective_adaptive - FixedDRQ_L4, 95% CI)")
    axes[0].set_title("Effect Size & Bootstrap Uncertainty")
    axes[0].grid(True, alpha=0.3)
    axes[1].barh(y_pos, sub_f["cnot_reduction_pct"], color="#2ca02c", alpha=0.85)
    axes[1].axvline(0.0, color="black", linestyle="--", lw=1)
    axes[1].set_xlabel("Mean CNOT Reduction (%) vs FixedDRQ_L4")
    axes[1].set_title("Two-Qubit Gate Savings")
    axes[1].grid(True, alpha=0.3)
    fig.suptitle("Figure 13 (Stage E Final): Held-Out Test Paired Differences & Resource Savings Across All 4 Benchmarks", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig13_final_paired_differences_forest")

    # Fig 14: Hardware-Inspired Aer Simulation on Held-Out Test
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for ax, ds in zip(axes, ["banknote_authentication", "breast_cancer"], strict=True):
        hm = df_hw[df_hw["dataset"] == ds].groupby("short_label")[["ideal_aer_macro_f1", "hw_inspired_macro_f1", "mean_state_fidelity"]].mean()
        xp, w = np.arange(len(hm)), 0.25
        ax.bar(xp - w, hm["ideal_aer_macro_f1"], width=w, label="Ideal Aer Test F1")
        ax.bar(xp, hm["hw_inspired_macro_f1"], width=w, label="HW-Inspired Aer Test F1")
        ax.bar(xp + w, hm["mean_state_fidelity"], width=w, label="State Fidelity")
        ax.set_xticks(xp)
        ax.set_xticklabels(hm.index, rotation=12, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, 1.08)
        ax.set_title(ds_titles[ds], fontweight="bold")
        ax.legend(fontsize=7.5)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Figure 14 (Stage E Final): Held-Out Test Hardware-Inspired Aer Simulation (Assumed Transmon Params — NOT Physical QPU)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig14_final_hardware_inspired_simulation")

    # Fig 15: Computational Overhead (Clean Offline Training Medians vs Held-Out Test Inference Medians)
    plot_pols = ["FixedDRQ_L4", "rule_based", "noise_unaware", "budget_constrained_val", "objective_adaptive"]
    sub15 = t11_fin[t11_fin["policy"].isin(plot_pols)]
    piv_tr = sub15.pivot(index="policy", columns="dataset", values="lib_train_clean_median_s").loc[plot_pols]
    piv_inf = sub15.pivot(index="policy", columns="dataset", values="heldout_test_infer_median_s").loc[plot_pols]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
    piv_tr.plot(kind="bar", ax=axes[0], rot=15)
    axes[0].set_ylabel("Offline Clean Library Training Median (s)")
    axes[0].set_title("Offline Candidate Training (Standby Outliers Separated)")
    axes[0].grid(True, axis="y", alpha=0.3)
    piv_inf.plot(kind="bar", ax=axes[1], rot=15)
    axes[1].set_ylabel("Held-Out Test Selected Circuit Inference Median (s)")
    axes[1].set_title("Stage E Held-Out Test Deployment Inference (10-Seed Median)")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.suptitle("Figure 15 (Stage E Final): Offline Library Overhead vs. Held-Out Test Deployment Latency", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig15_final_computational_overhead")

    # Fig 16: Confusion Matrices across all 4 Benchmarks at p=0.050 (Summed over 10 test seeds)
    fig, axes = plt.subplots(4, 3, figsize=(11.5, 13.5))
    pol_cols = [("FixedDRQ_L4", "FixedDRQ_L4 (p=0.05)"), ("objective_adaptive", "ObjectiveAdaptive (p=0.05)"), ("rule_based", "RuleBased (p=0.05)")]
    for r_idx, ds in enumerate(ds_order):
        for c_idx, (pol, plbl) in enumerate(pol_cols):
            ax = axes[r_idx, c_idx]
            g = df_pol[(df_pol["dataset"] == ds) & (df_pol["noise_rate"] == 0.050) & (df_pol["policy"] == pol)]
            cm = np.array([[int(g["test_tn"].sum()), int(g["test_fp"].sum())], [int(g["test_fn"].sum()), int(g["test_tp"].sum())]], dtype=float)
            cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
            ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
            for i in range(2):
                for j in range(2):
                    val_col = "white" if cm_norm[i, j] > 0.55 else "black"
                    ax.text(j, i, f"{int(cm[i, j])}\n({cm_norm[i, j]*100:.1f}%)", ha="center", va="center", color=val_col, fontsize=8.5, fontweight="bold")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8)
            ax.set_yticklabels(["True 0", "True 1"], fontsize=8)
            if r_idx == 0:
                ax.set_title(plbl, fontweight="bold", fontsize=9.5)
            if c_idx == 0:
                ax.set_ylabel(ds, fontweight="bold", fontsize=9)
    fig.suptitle("Figure 16 (Stage E Final): Summed 10-Seed Held-Out Test Confusion Matrices at p = 0.050", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig16_final_confusion_matrices")


def main() -> None:
    print("[1/4] Verifying all Stage E held-out predictions against reported CSVs...", flush=True)
    max_disc, n_preds = verify_test_predictions()
    print(f"  Verified {n_preds} Stage E held-out prediction rows | max_abs_discrepancy = {max_disc:.3e}", flush=True)
    assert max_disc < 1e-10, f"Prediction discrepancy too high: {max_disc}"

    print("[2/4] Computing final Stage E statistical analyses (Confirmatory + Nadeau-Bengio)...", flush=True)
    c_sum, desc_df, stat_df, rb_df, vt = compute_stage_e_statistics()

    print("[3/4] Generating conceptual Figures 01-05 (with 4-benchmark held-out overlay)...", flush=True)
    generate_conceptual_figs_01_to_05()

    print("[4/4] Generating Stage E Publication Figures 06-16 & Tables 01-13...", flush=True)
    generate_empirical_figs_and_tables(c_sum, desc_df, stat_df, rb_df, vt)
    print("Completed Stage E Verification, Statistics, Figures & Tables cleanly!", flush=True)


if __name__ == "__main__":
    main()
