"""
scripts/run_v3_2_analysis_and_verification.py
=============================================
Stage D (Part 2) of Protocol v3.2:
1. Independently verifies all 120 Banknote checkpoints across 6 depolarizing rates
   (194,400 observation-level validation predictions, 0.000e+00 target discrepancy).
2. Verifies canonical ASAP DAG resources across Banknote 4-qubit architectures.
3. Combines preserved results_v3_1/ (excluding duplicate estimated_noise_adaptive)
   with results_v3_2/ Banknote & fold-local Pipeline classical results.
4. Executes revised statistical analysis distinguishing confirmatory synthetic,
   untouched fixed-corpus repeated-holdout (Nadeau-Bengio variance corrected),
   and exploratory historical fixed-corpus (Breast Cancer) regimes.
5. Generates publication-quality v3.2 CSV + LaTeX tables and PDF/SVG/PNG figures.
Held-out test splits remain strictly LOCKED (test_split_accessed=False).
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats as st  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from src.adaptive_circuits.adaptive_qnn import NoiseAwareAdaptiveDRQ  # noqa: E402
from src.datasets.banknote_v3_2 import prepare_banknote_v3_2_splits  # noqa: E402
from src.optimization.resource_optimizer import compute_canonical_circuit_resources  # noqa: E402
from src.statistical_analysis import (  # noqa: E402
    adjust_p_values,
    cohens_dz,
    paired_bootstrap_ci,
    paired_t_test,
    rank_biserial_correlation,
    relative_reduction_pct,
    wilcoxon_test,
)

SEEDS = [42, 123, 2024, 2025, 2026, 7, 13, 99, 256, 512]
NOISE_RATES = [0.000, 0.001, 0.005, 0.010, 0.020, 0.050]
V3_1 = PROJECT_ROOT / "results_v3_1"
V3_2 = PROJECT_ROOT / "results_v3_2"
CKPT_V3_2 = V3_2 / "checkpoints"
STAT_DIR = V3_2 / "statistics"
FIG_DIR = V3_2 / "figures"
TAB_DIR = V3_2 / "tables"
for _d in (STAT_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _iqr(vals: np.ndarray) -> float:
    return float(np.percentile(vals, 75) - np.percentile(vals, 25)) if len(vals) > 0 else 0.0


def verify_banknote_predictions_and_metrics() -> tuple[float, int]:
    """Independently reload all 120 Banknote checkpoints and verify all 720 candidate rows."""
    df_cand = pd.read_csv(V3_2 / "v3_2_banknote_candidates.csv")
    pred_rows: list[dict[str, Any]] = []
    recomp_rows: list[dict[str, Any]] = []

    arch_ids = sorted(df_cand["arch_id"].unique())
    for seed in SEEDS:
        pack = prepare_banknote_v3_2_splits(seed=seed, allow_test=False)
        assert pack["test_locked"] is True
        X_va, y_va = pack["quantum_angles"]["val"]
        obs_ids = pack["indices"]["val"]
        for aid in arch_ids:
            ckpt = CKPT_V3_2 / f"banknote_authentication_seed{seed}_{aid}.npz"
            sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
            for p in NOISE_RATES:
                ch = "none" if p == 0.0 else "depolarizing"
                m = NoiseAwareAdaptiveDRQ.load_checkpoint(ckpt, noise_rate=p, noise_channel=ch)
                probs = np.asarray(m.predict_proba(X_va), dtype=float)
                p1 = probs[:, 1] if probs.ndim == 2 else probs
                preds = (p1 >= 0.5).astype(int)
                p_clip = np.clip(p1, 1e-12, 1.0 - 1e-12)
                logits = np.log(p_clip / (1.0 - p_clip))
                loss_val = float(-np.mean(y_va * np.log(p_clip) + (1 - y_va) * np.log(1.0 - p_clip)))

                for i in range(len(X_va)):
                    pred_rows.append({
                        "dataset": "banknote_authentication",
                        "observation_id": int(obs_ids[i]),
                        "seed": int(seed),
                        "arch_id": aid,
                        "noise_channel": ch,
                        "noise_rate": float(p),
                        "true_label": int(y_va[i]),
                        "predicted_label": int(preds[i]),
                        "predicted_probability": float(p1[i]),
                        "classification_score": float(logits[i]),
                        "checkpoint_sha256": sha[:16],
                    })

                try:
                    auc_v = float(roc_auc_score(y_va, p1))
                except ValueError:
                    auc_v = 0.5
                recomp_rows.append({
                    "dataset": "banknote_authentication",
                    "seed": int(seed),
                    "arch_id": aid,
                    "noise_rate": float(p),
                    "recomp_accuracy": float(accuracy_score(y_va, preds)),
                    "recomp_balanced_accuracy": float(balanced_accuracy_score(y_va, preds)),
                    "recomp_precision": float(precision_score(y_va, preds, average="macro", zero_division=0)),
                    "recomp_recall": float(recall_score(y_va, preds, average="macro", zero_division=0)),
                    "recomp_macro_f1": float(f1_score(y_va, preds, average="macro", zero_division=0)),
                    "recomp_mcc": float(matthews_corrcoef(y_va, preds)),
                    "recomp_roc_auc": auc_v,
                    "recomp_loss": loss_val,
                })

    pd.DataFrame(pred_rows).to_csv(V3_2 / "v3_2_banknote_validation_predictions.csv", index=False)
    df_re = pd.DataFrame(recomp_rows).merge(df_cand, on=["dataset", "seed", "arch_id", "noise_rate"])
    metric_pairs = [
        ("recomp_accuracy", "val_accuracy", "diff_acc"),
        ("recomp_balanced_accuracy", "val_balanced_accuracy", "diff_bal_acc"),
        ("recomp_precision", "val_precision", "diff_prec"),
        ("recomp_recall", "val_recall", "diff_rec"),
        ("recomp_macro_f1", "val_macro_f1", "diff_f1"),
        ("recomp_mcc", "val_mcc", "diff_mcc"),
        ("recomp_roc_auc", "val_roc_auc", "diff_auc"),
        ("recomp_loss", "val_loss", "diff_loss"),
    ]
    for rc, oc, dc in metric_pairs:
        df_re[dc] = np.abs(df_re[rc] - df_re[oc])
    df_re["max_abs_discrepancy"] = df_re[[d for _, _, d in metric_pairs]].max(axis=1)
    df_re.to_csv(V3_2 / "v3_2_independent_metric_verification.csv", index=False)
    max_disc = float(df_re["max_abs_discrepancy"].max())
    return max_disc, len(pred_rows)


def verify_banknote_resources() -> pd.DataFrame:
    """Verify canonical ASAP DAG resource accounting across all 12 Banknote 4q architectures."""
    df_cand = pd.read_csv(V3_2 / "v3_2_banknote_candidates.csv")
    cand0 = df_cand[df_cand["noise_rate"] == 0.0][
        ["arch_id", "depth", "entanglement", "circuit_depth", "cnot_gates", "total_gates", "trainable_parameters"]
    ].drop_duplicates().sort_values(["depth", "entanglement"])

    rows = []
    for _, r in cand0.iterrows():
        canon = compute_canonical_circuit_resources(
            n_qubits=4,
            depth=int(r["depth"]),
            entanglement=str(r["entanglement"]),
        )
        mismatches = (
            abs(int(r["circuit_depth"]) - int(canon["circuit_depth"]))
            + abs(int(r["cnot_gates"]) - int(canon["cnot_gates"]))
            + abs(int(r["total_gates"]) - int(canon["total_gates"]))
            + abs(int(r["trainable_parameters"]) - int(canon["trainable_parameters"]))
        )
        rows.append({
            "arch_id": str(r["arch_id"]),
            "depth": int(r["depth"]),
            "entanglement": str(r["entanglement"]),
            "recorded_circuit_depth": int(r["circuit_depth"]),
            "canonical_circuit_depth": int(canon["circuit_depth"]),
            "recorded_cnot_gates": int(r["cnot_gates"]),
            "canonical_cnot_gates": int(canon["cnot_gates"]),
            "recorded_total_gates": int(r["total_gates"]),
            "canonical_total_gates": int(canon["total_gates"]),
            "recorded_trainable_params": int(r["trainable_parameters"]),
            "canonical_trainable_params": int(canon["trainable_parameters"]),
            "total_mismatches": int(mismatches),
            "accounting_version": str(canon["resource_accounting_version"]),
        })
    res_df = pd.DataFrame(rows)
    assert int(res_df["total_mismatches"].sum()) == 0, "Canonical ASAP DAG resource mismatch detected!"
    res_df.to_csv(V3_2 / "v3_2_resource_verification.csv", index=False)
    return res_df


def combine_v3_1_and_v3_2_datasets() -> dict[str, pd.DataFrame]:
    """Assemble unified non-redundant v3.2 datasets without modifying v3_1."""
    df_c = pd.read_csv(V3_2 / "v3_2_classical_baselines.csv")
    df_c.to_csv(V3_2 / "v3_2_all_classical_baselines.csv", index=False)

    # Policies (exclude redundant estimated_noise_adaptive)
    p31 = pd.read_csv(V3_1 / "full_policy_comparison_v3_1.csv")
    p31 = p31[p31["policy"] != "estimated_noise_adaptive"].copy()
    p32_bn = pd.read_csv(V3_2 / "v3_2_banknote_policies.csv")
    df_pol = pd.concat([p31, p32_bn], ignore_index=True)
    df_pol.to_csv(V3_2 / "v3_2_all_policies.csv", index=False)

    # Ablations
    a31 = pd.read_csv(V3_1 / "full_ablation_studies_v3_1.csv")
    a32 = pd.read_csv(V3_2 / "v3_2_banknote_ablations.csv")
    df_ab = pd.concat([a31, a32], ignore_index=True)
    df_ab.to_csv(V3_2 / "v3_2_all_ablations.csv", index=False)

    # Extra noise channels (exclude redundant estimated_noise_adaptive)
    n31 = pd.read_csv(V3_1 / "full_noise_channel_robustness_v3_1.csv")
    n31 = n31[n31["policy"] != "estimated_noise_adaptive"].copy()
    n32 = pd.read_csv(V3_2 / "v3_2_banknote_noise_channels.csv")
    df_nc = pd.concat([n31, n32], ignore_index=True)
    df_nc.to_csv(V3_2 / "v3_2_all_noise_channels.csv", index=False)

    # Hardware-inspired simulation
    h31 = pd.read_csv(V3_1 / "full_hardware_inspired_v3_1.csv")
    h32 = pd.read_csv(V3_2 / "v3_2_banknote_hardware_inspired.csv")
    df_hw = pd.concat([h31, h32], ignore_index=True)
    df_hw.to_csv(V3_2 / "v3_2_all_hardware_inspired.csv", index=False)

    return {"classical": df_c, "policies": df_pol, "ablations": df_ab, "noise_channels": df_nc, "hw": df_hw}


def compute_v3_2_statistics(dfs: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_pol = dfs["policies"]
    df_c = dfs["classical"]

    regime_map = {
        "moons": ("confirmatory_independent_synthetic", 0.0, 0.10),
        "circles": ("confirmatory_independent_synthetic", 0.0, 0.10),
        "banknote_authentication": ("untouched_fixed_corpus_repeated_holdout", 270.0 / 808.0, 0.10 + 270.0 / 808.0),
        "breast_cancer": ("exploratory_historical_fixed_corpus", 114.0 / 341.0, 0.10 + 114.0 / 341.0),
    }

    # Classical summary
    c_sum = (
        df_c.groupby(["dataset", "feature_space", "model"])
        .agg(
            n_seeds=("seed", "count"),
            trainable_parameters=("trainable_parameters", "first"),
            tuning_budget=("tuning_budget", "first"),
            cv_f1_mean=("cv_macro_f1", "mean"),
            f1_mean=("eval_macro_f1", "mean"),
            f1_std=("eval_macro_f1", "std"),
            bal_acc_mean=("eval_balanced_accuracy", "mean"),
            mcc_mean=("eval_mcc", "mean"),
            roc_auc_mean=("eval_roc_auc", "mean"),
            train_time_mean_s=("train_time_s", "mean"),
            infer_time_mean_s=("infer_time_s", "mean"),
        )
        .reset_index()
    )
    c_sum.to_csv(STAT_DIR / "v3_2_classical_summary.csv", index=False)

    # Quantum descriptive stats
    desc_rows = []
    for (ds, p, pol), grp in df_pol.groupby(["dataset", "noise_rate", "policy"]):
        f1s = grp["val_macro_f1"].to_numpy(dtype=float)
        bals = grp["val_balanced_accuracy"].to_numpy(dtype=float)
        cnots = grp["cnot_gates"].to_numpy(dtype=float)
        depths = grp["circuit_depth"].to_numpy(dtype=float)
        desc_rows.append({
            "dataset": ds,
            "statistical_regime": regime_map[ds][0],
            "noise_rate": float(p),
            "policy": pol,
            "n_seeds": int(len(f1s)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s, ddof=1)),
            "f1_median": float(np.median(f1s)),
            "f1_iqr": _iqr(f1s),
            "bal_acc_mean": float(np.mean(bals)),
            "mcc_mean": float(grp["val_mcc"].mean()),
            "roc_auc_mean": float(grp["val_roc_auc"].mean()),
            "val_loss_mean": float(grp["val_loss"].mean()),
            "cnot_mean": float(np.mean(cnots)),
            "depth_mean": float(np.mean(depths)),
        })
    desc_df = pd.DataFrame(desc_rows)
    desc_df.to_csv(STAT_DIR / "v3_2_descriptive_stats.csv", index=False)

    # Paired comparative tests vs FixedDRQ_L4 + Nadeau-Bengio corrected t-test
    comp_pols = [
        "objective_adaptive",
        "budget_constrained_val",
        "unconstrained_val_tuned",
        "noise_unaware",
        "rule_based",
        "global_best_fixed",
        "NonEntanglingDRQ_Best",
    ]
    stat_rows = []
    for ds in sorted(df_pol["dataset"].unique()):
        reg_name, ratio_ev_tr, nb_scale = regime_map[ds]
        for p in sorted(df_pol["noise_rate"].unique()):
            sub_b = df_pol[(df_pol["dataset"] == ds) & (df_pol["noise_rate"] == p) & (df_pol["policy"] == "FixedDRQ_L4")].sort_values("seed")
            y_b = sub_b["val_macro_f1"].to_numpy(dtype=float)
            c_b = sub_b["cnot_gates"].to_numpy(dtype=float)
            for pol in comp_pols:
                sub_p = df_pol[(df_pol["dataset"] == ds) & (df_pol["noise_rate"] == p) & (df_pol["policy"] == pol)].sort_values("seed")
                y_p = sub_p["val_macro_f1"].to_numpy(dtype=float)
                c_p = sub_p["cnot_gates"].to_numpy(dtype=float)
                diff = y_p - y_b
                sd = float(np.std(diff, ddof=1))
                mean_d = float(np.mean(diff))
                ci_f1 = paired_bootstrap_ci(y_p, y_b, statistic="mean", n_bootstraps=2000, seed=42)
                ci_cnot = paired_bootstrap_ci(c_b, c_p, statistic="mean", n_bootstraps=2000, seed=42)
                w_res = wilcoxon_test(y_p, y_b)
                t_res = paired_t_test(y_p, y_b)

                # Nadeau-Bengio (2003) corrected resampled t-statistic
                if sd > 1e-12:
                    se_nb = np.sqrt(nb_scale) * sd
                    t_nb = mean_d / se_nb
                    p_nb = float(2.0 * st.t.sf(abs(t_nb), df=len(diff) - 1))
                else:
                    t_nb = 0.0
                    p_nb = 1.0

                stat_rows.append({
                    "dataset": ds,
                    "statistical_regime": reg_name,
                    "noise_rate": float(p),
                    "policy": pol,
                    "baseline": "FixedDRQ_L4",
                    "n_pairs": int(len(diff)),
                    "mean_f1_policy": float(np.mean(y_p)),
                    "std_f1_policy": float(np.std(y_p, ddof=1)),
                    "mean_f1_baseline": float(np.mean(y_b)),
                    "mean_f1_diff": mean_d,
                    "f1_diff_ci95_low": float(ci_f1["ci_lower"]),
                    "f1_diff_ci95_high": float(ci_f1["ci_upper"]),
                    "cnot_saved_mean": float(np.mean(c_b - c_p)),
                    "cnot_saved_ci95_low": float(ci_cnot["ci_lower"]),
                    "cnot_saved_ci95_high": float(ci_cnot["ci_upper"]),
                    "cnot_reduction_pct": relative_reduction_pct(float(np.mean(c_b)), float(np.mean(c_p))),
                    "cohens_dz": cohens_dz(y_p, y_b),
                    "rank_biserial_r": rank_biserial_correlation(y_p, y_b),
                    "wilcoxon_p_raw": float(w_res["p_value"]),
                    "paired_t_p_raw": float(t_res["p_value"]),
                    "nb_variance_factor": float(nb_scale),
                    "nadeau_bengio_t": float(t_nb),
                    "nadeau_bengio_p_raw": float(p_nb),
                })

    stat_df = pd.DataFrame(stat_rows)
    stat_df["wilcoxon_p_holm"] = np.nan
    stat_df["wilcoxon_p_fdr_bh"] = np.nan
    stat_df["nb_p_holm"] = np.nan
    for (_, _), idx in stat_df.groupby(["dataset", "policy"]).groups.items():
        idxs = sorted(idx)
        stat_df.loc[idxs, "wilcoxon_p_holm"] = adjust_p_values(stat_df.loc[idxs, "wilcoxon_p_raw"].to_list(), method="holm")
        stat_df.loc[idxs, "wilcoxon_p_fdr_bh"] = adjust_p_values(stat_df.loc[idxs, "wilcoxon_p_raw"].to_list(), method="fdr_bh")
        stat_df.loc[idxs, "nb_p_holm"] = adjust_p_values(stat_df.loc[idxs, "nadeau_bengio_p_raw"].to_list(), method="holm")
    stat_df.to_csv(STAT_DIR / "v3_2_statistical_analysis.csv", index=False)

    # ObjectiveAdaptive vs rule_based across all 4 datasets
    rb_rows = []
    for ds in sorted(df_pol["dataset"].unique()):
        reg_name, _, nb_scale = regime_map[ds]
        for p in sorted(df_pol["noise_rate"].unique()):
            oa = df_pol[(df_pol["dataset"] == ds) & (df_pol["noise_rate"] == p) & (df_pol["policy"] == "objective_adaptive")].sort_values("seed")["val_macro_f1"].to_numpy(dtype=float)
            rb = df_pol[(df_pol["dataset"] == ds) & (df_pol["noise_rate"] == p) & (df_pol["policy"] == "rule_based")].sort_values("seed")["val_macro_f1"].to_numpy(dtype=float)
            diff = oa - rb
            sd = float(np.std(diff, ddof=1))
            ci = paired_bootstrap_ci(oa, rb, seed=42)
            w = wilcoxon_test(oa, rb)
            t_nb = float(np.mean(diff) / (np.sqrt(nb_scale) * sd)) if sd > 1e-12 else 0.0
            p_nb = float(2.0 * st.t.sf(abs(t_nb), df=len(diff) - 1)) if sd > 1e-12 else 1.0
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
    rb_df.to_csv(STAT_DIR / "v3_2_stat_vs_rule_based.csv", index=False)

    return desc_df, stat_df, rb_df


def _write_tab_pair(stem: str, df: pd.DataFrame, caption: str) -> None:
    df.to_csv(TAB_DIR / f"{stem}.csv", index=False)
    tex = f"% Protocol v3.2 Verified Table ({stem})\n% {caption}\n" + df.to_latex(index=False, float_format="%.4f", escape=True)
    (TAB_DIR / f"{stem}.tex").write_text(tex, encoding="utf-8")


def generate_v3_2_tables_and_figures(dfs: dict[str, pd.DataFrame], desc_df: pd.DataFrame, stat_df: pd.DataFrame, rb_df: pd.DataFrame) -> None:
    df_c = dfs["classical"]
    df_pol = dfs["policies"]
    df_ab = dfs["ablations"]
    df_nc = dfs["noise_channels"]
    df_hw = dfs["hw"]

    # Tables
    c_sum = pd.read_csv(STAT_DIR / "v3_2_classical_summary.csv")
    _write_tab_pair("tab04_v3_2_classical_baselines", c_sum, "Fold-local Pipeline classical baselines across all 4 benchmarks (n=10).")
    _write_tab_pair("tab06_v3_2_proposed_vs_baselines", desc_df[desc_df["policy"].isin(["objective_adaptive", "FixedDRQ_L4", "budget_constrained_val", "rule_based"])], "Non-redundant Protocol v3.2 policy validation results across 4 datasets.")
    nc_sum = df_nc.groupby(["noise_channel", "dataset", "noise_rate", "policy"])[["val_macro_f1", "cnot_gates", "circuit_depth"]].mean().reset_index()
    _write_tab_pair("tab07_v3_2_noise_channels", nc_sum, "Multi-channel robustness across all 4 benchmarks (Bell-probe estimated_rule_based vs known-p).")
    ab_sum = df_ab.groupby(["dataset", "noise_rate", "ablation_variant"])[["val_macro_f1", "cnot_gates", "circuit_depth"]].mean().reset_index()
    _write_tab_pair("tab09_v3_2_ablations", ab_sum, "Controller penalty and constraint ablations across all 4 datasets.")
    _write_tab_pair("tab10_v3_2_statistical_analysis", stat_df, "Confirmatory + Nadeau-Bengio repeated-holdout statistical analysis across 4 datasets.")
    _write_tab_pair("tab10b_v3_2_oa_vs_rule_based", rb_df, "objective_adaptive vs heuristic rule_based with Holm and Nadeau-Bengio corrections.")

    df_hw["short_label"] = df_hw["model_label"].apply(lambda s: "ObjectiveAdaptive" if str(s).startswith("ObjectiveAdaptive") else str(s))
    hw_sum = df_hw.groupby(["dataset", "short_label"]).agg(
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
    _write_tab_pair("tab12_v3_2_hardware_inspired", hw_sum, "Hardware-inspired Aer evaluation on Breast Cancer (exploratory) & Banknote (untouched).")

    # Figures across all 4 benchmarks (2x2 layout cleanly)
    ds_order = ["banknote_authentication", "moons", "circles", "breast_cancer"]
    ds_titles = {
        "banknote_authentication": "Banknote (Untouched Real, 4q, N=1348)",
        "moons": "Two Moons (Confirmatory Synth, 2q)",
        "circles": "Circles (Confirmatory Synth, 2q)",
        "breast_cancer": "Breast Cancer (Exploratory Historical, 4q)",
    }

    # Fig 06 v3.2: Fold-local Classical Pipeline vs Quantum DRQ at p=0.0
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    for ax, ds in zip(axes.ravel(), ds_order, strict=True):
        c_grp = df_c[(df_c["dataset"] == ds) & (df_c["feature_space"] == "Reduced_Features")].groupby("model")["eval_macro_f1"]
        q_keep = ["FixedDRQ_L2", "FixedDRQ_L4", "FixedDRQ_L6", "NonEntanglingDRQ_Best", "objective_adaptive"]
        q_grp = df_pol[(df_pol["dataset"] == ds) & (df_pol["noise_rate"] == 0.0) & (df_pol["policy"].isin(q_keep))].groupby("policy")["val_macro_f1"]
        means = pd.concat([c_grp.mean(), q_grp.mean()])
        stds = pd.concat([c_grp.std(), q_grp.std()]).fillna(0.0)
        colors = ["#808080" if "Dummy" in m else ("#1f77b4" if m in c_grp.mean().index else "#d62728") for m in means.index]
        ax.barh(means.index, means.values, xerr=stds.values, capsize=2.5, color=colors, alpha=0.9)
        ax.set_xlim(0.0, 1.09)
        ax.set_title(ds_titles[ds], fontweight="bold")
        ax.set_xlabel("Validation Macro F1 (Mean ± SD)")
        for i, v in enumerate(means.values):
            ax.text(min(v + 0.015, 1.01), i, f"{v:.3f}", va="center", fontsize=7.5)
    fig.suptitle("Protocol v3.2: Fold-Local Classical Pipeline Baselines vs. Quantum DRQ (p=0.0, Validation Only)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig06_v3_2_classical_vs_quantum")

    # Fig 07 v3.2: Macro F1 vs Depolarizing Noise (Non-redundant policies)
    pol_traj = ["FixedDRQ_L4", "NonEntanglingDRQ_Best", "global_best_fixed", "noise_unaware", "rule_based", "budget_constrained_val", "objective_adaptive"]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))
    for ax, ds in zip(axes.ravel(), ds_order, strict=True):
        sub = df_pol[(df_pol["dataset"] == ds) & (df_pol["policy"].isin(pol_traj))]
        gm = sub.groupby(["policy", "noise_rate"])["val_macro_f1"].mean().unstack(0)
        gs = sub.groupby(["policy", "noise_rate"])["val_macro_f1"].std().unstack(0).fillna(0.0)
        for pol in pol_traj:
            if pol in gm.columns:
                ax.errorbar(gm.index, gm[pol], yerr=gs[pol], marker="o", capsize=2.5, lw=1.7, label=pol)
        ax.set_title(ds_titles[ds], fontweight="bold")
        ax.set_xlabel("Depolarizing Noise Rate p")
        ax.set_ylabel("Validation Macro F1 (Mean ± SD)")
        ax.set_ylim(0.55, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Protocol v3.2: Validation Macro F1 vs. Depolarizing Noise (Redundant Policy Removed)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig07_v3_2_macro_f1_vs_noise")

    # Fig 10 v3.2: CNOT Count Comparison
    p_res = ["FixedDRQ_L4", "noise_unaware", "rule_based", "budget_constrained_val", "unconstrained_val_tuned", "objective_adaptive"]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8))
    for ax, ds in zip(axes.ravel(), ds_order, strict=True):
        gm = df_pol[(df_pol["dataset"] == ds) & (df_pol["policy"].isin(p_res))].groupby(["policy", "noise_rate"])["cnot_gates"].mean().unstack(0)
        for pol in p_res:
            if pol in gm.columns:
                ax.plot(gm.index, gm[pol], marker="s", lw=1.8, label=pol)
        ax.set_title(ds_titles[ds], fontweight="bold")
        ax.set_xlabel("Depolarizing Noise Rate p")
        ax.set_ylabel("Mean Two-Qubit CNOT Gates")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.2)
    fig.suptitle("Protocol v3.2: Selected CNOT Gate Scaling Across Noise Probabilities", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig10_v3_2_cnot_count_comparison")

    # Fig 13 v3.2: Paired Differences Forest Plot across 4 datasets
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
    axes[0].set_xlabel("Paired Δ Macro F1 (objective_adaptive - FixedDRQ_L4, 95% Bootstrap CI)")
    axes[0].set_title("Paired Effect Size & Bootstrap Uncertainty")
    axes[0].grid(True, alpha=0.3)
    axes[1].barh(y_pos, sub_f["cnot_reduction_pct"], color="#2ca02c", alpha=0.85)
    axes[1].axvline(0.0, color="black", linestyle="--", lw=1)
    axes[1].set_xlabel("Mean CNOT Reduction (%) vs FixedDRQ_L4")
    axes[1].set_title("Two-Qubit Gate Savings")
    axes[1].grid(True, alpha=0.3)
    fig.suptitle("Protocol v3.2: Paired Performance Differences & CNOT Savings Across All 4 Benchmarks", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig13_v3_2_paired_differences_forest")

    # Fig 14 v3.2: Hardware-Inspired Aer Simulation (Breast Cancer + Banknote)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for ax, ds in zip(axes, ["banknote_authentication", "breast_cancer"], strict=True):
        sub_h = df_hw[df_hw["dataset"] == ds]
        hm = sub_h.groupby("short_label")[["ideal_aer_macro_f1", "hw_inspired_macro_f1", "mean_state_fidelity"]].mean()
        xp = np.arange(len(hm))
        w = 0.25
        ax.bar(xp - w, hm["ideal_aer_macro_f1"], width=w, label="Ideal Aer F1")
        ax.bar(xp, hm["hw_inspired_macro_f1"], width=w, label="HW-Inspired Aer F1")
        ax.bar(xp + w, hm["mean_state_fidelity"], width=w, label="State Fidelity")
        ax.set_xticks(xp)
        ax.set_xticklabels(hm.index, rotation=12, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, 1.08)
        ax.set_title(ds_titles[ds], fontweight="bold")
        ax.legend(fontsize=7.5)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Protocol v3.2: Hardware-Inspired Aer Simulation (Assumed Transmon Params — NOT Physical QPU)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig14_v3_2_hardware_inspired_simulation")

    # Fig 08 v3.2: Balanced Accuracy vs Depolarizing Noise across 4 datasets
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))
    for ax, ds in zip(axes.ravel(), ds_order, strict=True):
        sub = df_pol[(df_pol["dataset"] == ds) & (df_pol["policy"].isin(pol_traj))]
        gm = sub.groupby(["policy", "noise_rate"])["val_balanced_accuracy"].mean().unstack(0)
        gs = sub.groupby(["policy", "noise_rate"])["val_balanced_accuracy"].std().unstack(0).fillna(0.0)
        for pol in pol_traj:
            if pol in gm.columns:
                ax.errorbar(gm.index, gm[pol], yerr=gs[pol], marker="o", capsize=2.5, lw=1.7, label=pol)
        ax.set_title(ds_titles[ds], fontweight="bold")
        ax.set_xlabel("Depolarizing Noise Rate p")
        ax.set_ylabel("Validation Balanced Accuracy (Mean ± SD)")
        ax.set_ylim(0.55, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Protocol v3.2: Validation Balanced Accuracy vs. Depolarizing Noise (All 4 Benchmarks)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig08_v3_2_balanced_accuracy")

    # Fig 09 v3.2: Selected Canonical Depth vs Noise across 4 datasets
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8))
    for ax, ds in zip(axes.ravel(), ds_order, strict=True):
        gm = df_pol[(df_pol["dataset"] == ds) & (df_pol["policy"].isin(p_res))].groupby(["policy", "noise_rate"])["circuit_depth"].mean().unstack(0)
        for pol in p_res:
            if pol in gm.columns:
                ax.plot(gm.index, gm[pol], marker="^", lw=1.8, label=pol)
        ax.set_title(ds_titles[ds], fontweight="bold")
        ax.set_xlabel("Depolarizing Noise Rate p")
        ax.set_ylabel("Mean Selected Canonical ASAP Depth")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.2)
    fig.suptitle("Protocol v3.2: Selected Canonical DAG Depth Across Noise Probabilities", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig09_v3_2_depth_vs_noise")

    # Fig 11 v3.2: Pareto Frontier (Validation Macro F1 vs CNOT Gates at p=0.010)
    pareto_pols = ["FixedDRQ_L1", "FixedDRQ_L2", "FixedDRQ_L4", "FixedDRQ_L6", "NonEntanglingDRQ_Best", "rule_based", "noise_unaware", "budget_constrained_val", "objective_adaptive"]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))
    for ax, ds in zip(axes.ravel(), ds_order, strict=True):
        sub_p = df_pol[(df_pol["dataset"] == ds) & (df_pol["noise_rate"] == 0.010) & (df_pol["policy"].isin(pareto_pols))]
        gm_p = sub_p.groupby("policy")[["cnot_gates", "val_macro_f1"]].mean()
        for pol, row in gm_p.iterrows():
            marker = "*" if pol == "objective_adaptive" else "o"
            ms = 140 if pol == "objective_adaptive" else 65
            color = "#d62728" if pol == "objective_adaptive" else "#1f77b4"
            ax.scatter(row["cnot_gates"], row["val_macro_f1"], s=ms, marker=marker, color=color, zorder=4)
            ax.annotate(pol, (row["cnot_gates"], row["val_macro_f1"]), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_title(ds_titles[ds], fontweight="bold")
        ax.set_xlabel("Mean Two-Qubit CNOT Gates (p = 0.010)")
        ax.set_ylabel("Validation Macro F1")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Protocol v3.2: Validation Pareto Frontier at Depolarizing Rate p = 0.010", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig11_v3_2_pareto_frontier")

    # Fig 12 v3.2: Controller Penalty Ablations & Multi-Channel Summary (p=0.020)
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))
    for ax, ds in zip(axes.ravel(), ds_order, strict=True):
        sub_a = df_ab[(df_ab["dataset"] == ds) & (df_ab["noise_rate"] == 0.020)]
        gm_a = sub_a.groupby("ablation_variant")[["val_macro_f1", "cnot_gates"]].mean().sort_values("val_macro_f1")
        ax.barh(gm_a.index, gm_a["val_macro_f1"], color="#2ca02c", alpha=0.85)
        ax.set_xlim(0.50, 1.05)
        ax.set_title(ds_titles[ds], fontweight="bold")
        ax.set_xlabel("Validation Macro F1 at p = 0.020")
        for i, (_, r_a) in enumerate(gm_a.iterrows()):
            ax.text(min(r_a["val_macro_f1"] + 0.008, 1.01), i, f"{r_a['val_macro_f1']:.3f} ({r_a['cnot_gates']:.1f} CX)", va="center", fontsize=7.2)
    fig.suptitle("Protocol v3.2: Penalty & Constraint Ablation Comparison (p = 0.020, All 4 Benchmarks)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig12_v3_2_ablations_multichannel")

    # Table 08 v3.2: Resource Consumption Summary across all 4 datasets
    tab08_df = df_pol[df_pol["policy"].isin(["FixedDRQ_L1", "FixedDRQ_L2", "FixedDRQ_L4", "FixedDRQ_L6", "NonEntanglingDRQ_Best", "rule_based", "budget_constrained_val", "objective_adaptive"])].groupby(
        ["dataset", "noise_rate", "policy"]
    )[["circuit_depth", "cnot_gates", "total_gates", "trainable_parameters"]].mean().reset_index()
    _write_tab_pair("tab08_v3_2_resource_consumption", tab08_df, "Canonical ASAP DAG resource consumption across all 4 datasets.")

    # Banknote timing regime audit + Combined 4-dataset Fig 15
    df_bn_cand0 = pd.read_csv(V3_2 / "v3_2_banknote_candidates.csv")
    df_bn_cand0 = df_bn_cand0[df_bn_cand0["noise_rate"] == 0.0].copy()
    bn_lib = df_bn_cand0.groupby("seed").agg(
        total_library_train_time_s=("train_time_s", "sum"),
        n_sleep_outliers_gt1500s=("train_time_s", lambda s: int((s > 1500.0).sum())),
    ).reset_index()
    bn_lib["timing_regime"] = np.where(bn_lib["n_sleep_outliers_gt1500s"] > 0, "interrupted_sleep_dilated", "clean_active_cpu")
    bn_audit = bn_lib.groupby("timing_regime").agg(
        n_seeds=("seed", "count"),
        seeds=("seed", lambda s: ",".join(str(int(x)) for x in sorted(s.tolist()))),
        library_train_mean_s=("total_library_train_time_s", "mean"),
        library_train_std_s=("total_library_train_time_s", "std"),
        library_train_median_s=("total_library_train_time_s", "median"),
        library_train_min_s=("total_library_train_time_s", "min"),
        library_train_max_s=("total_library_train_time_s", "max"),
    ).reset_index()
    _write_tab_pair("tab11_v3_2_banknote_timing_audit", bn_audit, "Banknote timing regime audit separating standby-dilated seeds from clean active-CPU runs.")

    clean_bn_seeds = set(bn_lib[bn_lib["timing_regime"] == "clean_active_cpu"]["seed"].tolist())
    t11_prev = pd.read_csv(V3_2 / "tables" / "tab11_computational_overhead_v3_2.csv")
    bn_pol = dfs["policies"][dfs["policies"]["dataset"] == "banknote_authentication"]
    bn_rows = []
    for pol, g in bn_pol.groupby("policy"):
        clean_g = g[g["seed"].isin(clean_bn_seeds)] if len(clean_bn_seeds) > 0 else g
        bn_rows.append({
            "dataset": "banknote_authentication",
            "policy": pol,
            "n_total_seeds": int(g["seed"].nunique()),
            "n_clean_active_seeds": int(clean_g["seed"].nunique()),
            "lib_train_10seed_median_s": float(g["total_library_train_time_s"].median()),
            "lib_train_clean_mean_s": float(clean_g["total_library_train_time_s"].mean()),
            "lib_train_clean_median_s": float(clean_g["total_library_train_time_s"].median()),
            "noisy_val_eval_median_s": float(g["noisy_val_eval_time_s"].median()),
            "selection_time_median_s": float(g["selection_time_s"].median()),
            "selected_inference_median_s": float(g["selected_inference_time_s"].median()),
            "circuit_depth_mean": float(g["circuit_depth"].mean()),
            "cnot_gates_mean": float(g["cnot_gates"].mean()),
        })
    t11_all = pd.concat([t11_prev, pd.DataFrame(bn_rows)], ignore_index=True)
    _write_tab_pair("tab11_v3_2_all_datasets_overhead", t11_all, "Clean active-CPU overhead across all 4 datasets (sleep-dilated/zero-timer outliers isolated).")

    # Fig 15 v3.2 across all 4 datasets
    plot_pols = ["FixedDRQ_L4", "rule_based", "noise_unaware", "budget_constrained_val", "objective_adaptive"]
    sub15 = t11_all[t11_all["policy"].isin(plot_pols)]
    piv_tr = sub15.pivot(index="policy", columns="dataset", values="lib_train_clean_median_s").loc[plot_pols]
    piv_inf = sub15.pivot(index="policy", columns="dataset", values="selected_inference_median_s").loc[plot_pols]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
    piv_tr.plot(kind="bar", ax=axes[0], rot=15)
    axes[0].set_ylabel("Clean Active-CPU Library Training Median (s)")
    axes[0].set_title("Candidate Library Training (Clean Active Seeds Only)")
    axes[0].grid(True, axis="y", alpha=0.3)
    piv_inf.plot(kind="bar", ax=axes[1], rot=15)
    axes[1].set_ylabel("Selected Circuit Validation Inference Median (s)")
    axes[1].set_title("Selected Circuit Density-Matrix Inference (10-Seed Median)")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.suptitle("Protocol v3.2: Computational Overhead Across All 4 Datasets (Standby Outliers Isolated)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig15_v3_2_all_datasets_overhead")


def main() -> None:
    print("[1/5] Verifying 120 Banknote checkpoints & 194,400 validation predictions...", flush=True)
    max_disc, n_preds = verify_banknote_predictions_and_metrics()
    print(f"  Verified {n_preds} Banknote predictions | max_abs_discrepancy = {max_disc:.3e}", flush=True)
    assert max_disc < 1e-10, f"Metric discrepancy too high: {max_disc}"

    print("[2/5] Verifying canonical ASAP DAG resources across Banknote 4q architectures...", flush=True)
    res_df = verify_banknote_resources()
    print(f"  Verified {len(res_df)} architectures | total_mismatches = {int(res_df['total_mismatches'].sum())}", flush=True)

    print("[3/5] Assembling unified v3.2 CSVs...", flush=True)
    dfs = combine_v3_1_and_v3_2_datasets()

    print("[4/5] Computing confirmatory + Nadeau-Bengio repeated-holdout statistics...", flush=True)
    desc_df, stat_df, rb_df = compute_v3_2_statistics(dfs)

    print("[5/5] Generating v3.2 tables and figures...", flush=True)
    generate_v3_2_tables_and_figures(dfs, desc_df, stat_df, rb_df)
    print("Completed Protocol v3.2 Stage D Analysis & Verification cleanly!", flush=True)


if __name__ == "__main__":
    main()
