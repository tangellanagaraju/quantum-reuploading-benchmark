"""scripts/run_preliminary_ablations.py
====================================
Phase 6: Preliminary Ablation Studies for NA-ADR-HQNN
-----------------------------------------------------
Researcher: Tangella Nagaraju
Project: Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical NNs
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_circuits.adaptive_qnn import NoiseAwareAdaptiveDRQ  # noqa: E402
from src.datasets.dataset_loader import load_raw_dataset, prepare_stratified_splits  # noqa: E402

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

ABLATION_SEEDS = [42, 123, 2024]
NOISE_LEVELS = [0.0, 0.010, 0.020]


def run_ablations():
    print("=" * 80)
    print("PHASE 6: PRELIMINARY ABLATION BENCHMARKS")
    print("=" * 80)

    ablation_records: list[dict[str, Any]] = []

    for seed in ABLATION_SEEDS:
        print(f"\n>>> Running Seed {seed} on Breast Cancer <<<")
        X, y, _ = load_raw_dataset("breast_cancer", seed=seed)
        splits = prepare_stratified_splits(X, y, seed=seed)
        X_tr, y_tr = splits["train"]
        X_va, y_va = splits["val"]

        # PCA to 4 qubits
        pca = PCA(n_components=4, random_state=seed)
        X_tr = pca.fit_transform(X_tr)
        X_va = pca.transform(X_va)

        # MinMax scale to [0, pi]
        scaler = MinMaxScaler(feature_range=(0.0, np.pi))
        X_tr = scaler.fit_transform(X_tr)
        X_va = scaler.transform(X_va)

        # Subsample for fast, consistent NISQ benchmark evaluation
        sub_n_tr = min(30, len(X_tr))
        sub_n_va = min(20, len(X_va))
        X_tr_s = X_tr[:sub_n_tr]
        y_tr_s = y_tr[:sub_n_tr]
        X_va_s = X_va[:sub_n_va]
        y_va_s = y_va[:sub_n_va]

        # Pre-train base model variants on clean training data once per seed
        print("  Pre-training 5 ablation variants on clean data...")

        # 1. Full NA-ADR-HQNN base
        m_full_base = NoiseAwareAdaptiveDRQ(
            n_qubits=4, depth=4, entanglement="linear", noise_rate=0.0,
            angle_scaling=1.0, epochs=5, batch_size=10, seed=seed
        )
        m_full_base.fit(X_tr_s, y_tr_s)

        # 2. Fixed Depth L=4 base
        m_no_depth_base = NoiseAwareAdaptiveDRQ(
            n_qubits=4, depth=4, entanglement="linear", noise_rate=0.0,
            angle_scaling=1.0, epochs=5, batch_size=10, seed=seed
        )
        m_no_depth_base.weights = np.copy(m_full_base.weights)

        # 3. No noise awareness (alpha=1.0)
        m_no_noise_base = NoiseAwareAdaptiveDRQ(
            n_qubits=4, depth=4, entanglement="linear", noise_rate=0.0,
            angle_scaling=1.0, epochs=5, batch_size=10, seed=seed
        )
        m_no_noise_base.weights = np.copy(m_full_base.weights)

        # 4. Forced entanglement (linear CNOTs)
        m_forced_base = NoiseAwareAdaptiveDRQ(
            n_qubits=4, depth=2, entanglement="linear", noise_rate=0.0,
            angle_scaling=1.0, epochs=5, batch_size=10, seed=seed
        )
        m_forced_base.fit(X_tr_s, y_tr_s)

        # 5. No entanglement (separable)
        m_sep_base = NoiseAwareAdaptiveDRQ(
            n_qubits=4, depth=2, entanglement="none", noise_rate=0.0,
            angle_scaling=1.0, epochs=5, batch_size=10, seed=seed
        )
        m_sep_base.fit(X_tr_s, y_tr_s)

        for p in NOISE_LEVELS:
            print(f"  --- Noise Level p={p:.3f} ---", flush=True)

            # 1. Full Proposed NA-ADR-HQNN (Adaptive depth and entanglement under noise)
            m_full = NoiseAwareAdaptiveDRQ(
                n_qubits=4, noise_rate=p, epochs=5, batch_size=10, seed=seed
            )
            m_full.fit(X_tr_s, y_tr_s)
            ev_full = m_full.evaluate(X_va_s, y_va_s)
            ablation_records.append({
                "ablation_id": "full_na_adr_hqnn",
                "variant_name": "Full Proposed NA-ADR-HQNN",
                "seed": seed, "noise_rate": p,
                "accuracy": ev_full["accuracy"],
                "balanced_accuracy": ev_full["balanced_accuracy"],
                "macro_f1": ev_full["macro_f1"],
                "cnot_gates": ev_full["cnot_gates"],
                "total_gates": ev_full["total_gates"],
                "circuit_depth": ev_full["circuit_depth"],
            })

            # 2. Ablation: No Adaptive Depth (Fixed L=4 evaluated under noise p)
            m_no_depth = NoiseAwareAdaptiveDRQ(
                n_qubits=4, depth=4, entanglement="linear", noise_rate=p,
                angle_scaling=1.0, seed=seed
            )
            m_no_depth.weights = np.copy(m_no_depth_base.weights)
            ev_no_depth = m_no_depth.evaluate(X_va_s, y_va_s)
            ablation_records.append({
                "ablation_id": "no_adaptive_depth",
                "variant_name": "Ablation: Fixed Depth (L=4)",
                "seed": seed, "noise_rate": p,
                "accuracy": ev_no_depth["accuracy"],
                "balanced_accuracy": ev_no_depth["balanced_accuracy"],
                "macro_f1": ev_no_depth["macro_f1"],
                "cnot_gates": ev_no_depth["cnot_gates"],
                "total_gates": ev_no_depth["total_gates"],
                "circuit_depth": ev_no_depth["circuit_depth"],
            })

            # 3. Ablation: No Noise Awareness (alpha=1.0, depth adaptive but no angle scaling)
            m_no_noise = NoiseAwareAdaptiveDRQ(
                n_qubits=4, noise_rate=p, angle_scaling=1.0, epochs=5, batch_size=10, seed=seed
            )
            m_no_noise.fit(X_tr_s, y_tr_s)
            ev_no_noise = m_no_noise.evaluate(X_va_s, y_va_s)
            ablation_records.append({
                "ablation_id": "no_noise_awareness",
                "variant_name": "Ablation: No Angle Scaling (alpha=1.0)",
                "seed": seed, "noise_rate": p,
                "accuracy": ev_no_noise["accuracy"],
                "balanced_accuracy": ev_no_noise["balanced_accuracy"],
                "macro_f1": ev_no_noise["macro_f1"],
                "cnot_gates": ev_no_noise["cnot_gates"],
                "total_gates": ev_no_noise["total_gates"],
                "circuit_depth": ev_no_noise["circuit_depth"],
            })

            # 4. Ablation: Forced Entanglement (Forced linear CNOTs even at p=0.02)
            m_forced = NoiseAwareAdaptiveDRQ(
                n_qubits=4, depth=2, entanglement="linear", noise_rate=p, seed=seed
            )
            m_forced.weights = np.copy(m_forced_base.weights)
            ev_forced = m_forced.evaluate(X_va_s, y_va_s)
            ablation_records.append({
                "ablation_id": "forced_entanglement",
                "variant_name": "Ablation: Forced CNOTs (No Pruning)",
                "seed": seed, "noise_rate": p,
                "accuracy": ev_forced["accuracy"],
                "balanced_accuracy": ev_forced["balanced_accuracy"],
                "macro_f1": ev_forced["macro_f1"],
                "cnot_gates": ev_forced["cnot_gates"],
                "total_gates": ev_forced["total_gates"],
                "circuit_depth": ev_forced["circuit_depth"],
            })

            # 5. Ablation: No Entanglement (Separable 0 CNOTs across all noise rates)
            m_sep = NoiseAwareAdaptiveDRQ(
                n_qubits=4, depth=2, entanglement="none", noise_rate=p, seed=seed
            )
            m_sep.weights = np.copy(m_sep_base.weights)
            ev_sep = m_sep.evaluate(X_va_s, y_va_s)
            ablation_records.append({
                "ablation_id": "no_entanglement",
                "variant_name": "Ablation: Separable (0 CNOTs Always)",
                "seed": seed, "noise_rate": p,
                "accuracy": ev_sep["accuracy"],
                "balanced_accuracy": ev_sep["balanced_accuracy"],
                "macro_f1": ev_sep["macro_f1"],
                "cnot_gates": ev_sep["cnot_gates"],
                "total_gates": ev_sep["total_gates"],
                "circuit_depth": ev_sep["circuit_depth"],
            })

            print(f"    Full Acc={ev_full['accuracy']:.4f} | NoDepth Acc={ev_no_depth['accuracy']:.4f} | "
                  f"ForcedCNOT Acc={ev_forced['accuracy']:.4f} | Separable Acc={ev_sep['accuracy']:.4f}", flush=True)

    df_abl = pd.DataFrame(ablation_records)
    df_abl.to_csv(TABLES_DIR / "preliminary_ablation_results.csv", index=False)
    print(f"\n[Artifact] Saved ablation results to: {TABLES_DIR / 'preliminary_ablation_results.csv'}")


if __name__ == "__main__":
    run_ablations()
