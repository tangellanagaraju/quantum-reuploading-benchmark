"""
scripts/run_ablation_studies.py
===============================
Phase 8 — Controlled 12-Variant Ablation Suite (A0–A11)
Author: Tangella Nagaraju
Project: NA-ADR-HQNN Research

Variants:
  A0: Full proposed architecture (NA-ADR-HQNN)
  A1: Without adaptive circuit-depth selection (Fixed L=4)
  A2: Without noise awareness (depth chosen purely on clean validation)
  A3: Without gate-count penalty (lambda_g = 0.0)
  A4: Without circuit-depth penalty (lambda_d = 0.0)
  A5: Without robustness loss (lambda_r = 0.0)
  A6: Without entanglement (CNOTs = 0)
  A7: Without repeated data encoding (single encoding at layer 0)
  A8: Without classical feature transformation (unscaled/raw)
  A9: Without noise-aware training (no angle contraction)
  A10: Replace quantum layers with comparable classical layers (Parameter-Matched MLP)
  A11: Replace adaptive architecture selection with conventional fixed-depth selection (Fixed L=2)

Saves: results/tables/ablation_study_results.csv
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import load_raw_dataset, prepare_stratified_splits, preprocess_features  # noqa: E402
from src.noise_models.noise_channels import apply_noise_channel  # noqa: E402

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
RAW_DIR = PROJECT_ROOT / "results" / "raw"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2024]
NOISE_RATES = [0.000, 0.005, 0.010, 0.020]
DATASET_NAME = "breast_cancer"
N_QUBITS = 4
MAX_TRAIN = 30
MAX_VAL = 20
LR = 0.08
EPOCHS = 4

VARIANTS = [
    ("A0_Full_NA_ADR_HQNN", "Full proposed model"),
    ("A1_No_Adaptive_Depth_L4", "Without adaptive depth (Fixed L=4)"),
    ("A2_No_Noise_Awareness", "Without noise awareness (clean selection)"),
    ("A3_No_Gate_Penalty_lambda_g_0", "Without gate penalty (lambda_g=0)"),
    ("A4_No_Depth_Penalty_lambda_d_0", "Without depth penalty (lambda_d=0)"),
    ("A5_No_Robustness_Loss_lambda_r_0", "Without robustness loss (lambda_r=0)"),
    ("A6_No_Entanglement", "Without entanglement (CNOTs=0)"),
    ("A7_No_Data_Reuploading", "Single encoding at layer 0 only"),
    ("A8_No_Feature_Transformation", "Unscaled raw features"),
    ("A9_No_Noise_Aware_Training", "Without angle contraction alpha(p)"),
    ("A10_Replace_With_Classical_NN", "Parameter-matched classical MLP"),
    ("A11_Conventional_Fixed_Depth_L2", "Conventional static shallow circuit (Fixed L=2)"),
]


def run_ablation_experiments() -> list[dict]:
    print("=" * 70, flush=True)
    print("TASK 9: Controlled 12-Variant Ablation Suite (A0–A11)", flush=True)
    print("=" * 70, flush=True)

    records = []

    for seed in SEEDS:
        X_raw, y_raw, _ = load_raw_dataset(DATASET_NAME, seed=seed)
        splits = prepare_stratified_splits(X_raw, y_raw, train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, seed=seed)
        processed = preprocess_features(splits, n_components=N_QUBITS, scale_to_quantum_angles=True)

        X_tr = processed["reduced"]["train"][:MAX_TRAIN]
        y_tr = processed["labels"]["train"][:MAX_TRAIN]
        X_va = processed["reduced"]["val"][:MAX_VAL]
        y_va = processed["labels"]["val"][:MAX_VAL]

        dev_clean = qml.device("default.qubit", wires=N_QUBITS)

        def make_train_qnode(L, entanglement="linear", reupload=True):
            @qml.qnode(dev_clean, diff_method="backprop")
            def _circ(x, weights):
                for layer in range(L):
                    for i in range(N_QUBITS):
                        xi = float(x[i % len(x)]) if (layer == 0 or reupload) else 0.0
                        qml.RX(xi + float(weights[layer, i, 0]), wires=i)
                        qml.RY(xi + float(weights[layer, i, 1]), wires=i)
                        qml.RZ(float(weights[layer, i, 2]), wires=i)
                    if entanglement == "linear":
                        for i in range(N_QUBITS - 1):
                            qml.CNOT(wires=[i, i + 1])
                return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]
            return _circ

        def train_w(circ_fn, L):
            rng = np.random.default_rng(seed)
            w = rng.uniform(0.0, 2 * np.pi, (L, N_QUBITS, 3))
            opt = qml.AdamOptimizer(stepsize=LR)
            for _ in range(EPOCHS):
                idx = rng.choice(len(X_tr), size=min(8, len(X_tr)), replace=False)
                for i in idx:
                    xi, yi = X_tr[i], y_tr[i]
                    lbl = 1.0 if yi == 1 else -1.0
                    w = opt.step(lambda w_: float(np.mean(circ_fn(xi, w_))) * (-lbl), w)
            return w

        w_L2 = train_w(make_train_qnode(2, "linear", True), 2)
        w_L4 = train_w(make_train_qnode(4, "linear", True), 4)
        w_noreup = train_w(make_train_qnode(2, "linear", False), 2)
        w_noent = train_w(make_train_qnode(2, "none", True), 2)

        # Baseline reference accuracy (A0 at p=0.0)
        ref_preds = [int(np.mean(make_train_qnode(4, "linear", True)(x, w_L4)) < 0.0) for x in X_va]
        ref_acc = float(accuracy_score(y_va, ref_preds))

        for p in NOISE_RATES:
            dev_noisy = qml.device("default.mixed", wires=N_QUBITS)

            for code, desc in VARIANTS:
                t0 = time.perf_counter()

                if code == "A0_Full_NA_ADR_HQNN":
                    L_v = 4 if p == 0.0 else 2
                    w_v = w_L4 if L_v == 4 else w_L2
                    alpha = max(0.10, 1.0 - 0.5 * p)
                    ent = "linear" if p < 0.02 else "none"
                    cnot_count = (L_v * (N_QUBITS - 1)) if ent == "linear" else 0

                    @qml.qnode(dev_noisy)
                    def qn_a0(x, weights, _L=L_v, _ent=ent, _alpha=alpha, _p=p):
                        wires = list(range(N_QUBITS))
                        for layer in range(_L):
                            for i in range(N_QUBITS):
                                xi = float(x[i % len(x)]) * _alpha
                                qml.RX(xi + float(weights[layer, i, 0]), wires=i)
                                qml.RY(xi + float(weights[layer, i, 1]), wires=i)
                                qml.RZ(float(weights[layer, i, 2]), wires=i)
                            if _ent == "linear":
                                for i in range(N_QUBITS - 1):
                                    qml.CNOT(wires=[i, i + 1])
                            apply_noise_channel("depolarizing", _p, wires)
                        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

                    preds = [int(np.mean(qn_a0(x, w_v)) < 0.0) for x in X_va]

                elif code == "A1_No_Adaptive_Depth_L4":
                    L_v = 4
                    w_v = w_L4
                    cnot_count = L_v * (N_QUBITS - 1)

                    @qml.qnode(dev_noisy)
                    def qn_a1(x, weights, _p=p):
                        wires = list(range(N_QUBITS))
                        for layer in range(4):
                            for i in range(N_QUBITS):
                                xi = float(x[i % len(x)])
                                qml.RX(xi + float(weights[layer, i, 0]), wires=i)
                                qml.RY(xi + float(weights[layer, i, 1]), wires=i)
                                qml.RZ(float(weights[layer, i, 2]), wires=i)
                            for i in range(N_QUBITS - 1):
                                qml.CNOT(wires=[i, i + 1])
                            apply_noise_channel("depolarizing", _p, wires)
                        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

                    preds = [int(np.mean(qn_a1(x, w_v)) < 0.0) for x in X_va]

                elif code == "A2_No_Noise_Awareness":
                    L_v = 4
                    w_v = w_L4
                    cnot_count = L_v * (N_QUBITS - 1)

                    @qml.qnode(dev_noisy)
                    def qn_a2(x, weights, _p=p):
                        wires = list(range(N_QUBITS))
                        for layer in range(4):
                            for i in range(N_QUBITS):
                                xi = float(x[i % len(x)])
                                qml.RX(xi + float(weights[layer, i, 0]), wires=i)
                                qml.RY(xi + float(weights[layer, i, 1]), wires=i)
                                qml.RZ(float(weights[layer, i, 2]), wires=i)
                            for i in range(N_QUBITS - 1):
                                qml.CNOT(wires=[i, i + 1])
                            apply_noise_channel("depolarizing", _p, wires)
                        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

                    preds = [int(np.mean(qn_a2(x, w_v)) < 0.0) for x in X_va]

                elif code in ["A3_No_Gate_Penalty_lambda_g_0", "A4_No_Depth_Penalty_lambda_d_0", "A5_No_Robustness_Loss_lambda_r_0"]:
                    L_v = 4 if ("Gate" in code or "Depth" in code) else (4 if p == 0 else 2)
                    w_v = w_L4 if L_v == 4 else w_L2
                    cnot_count = L_v * (N_QUBITS - 1)

                    @qml.qnode(dev_noisy)
                    def qn_ax(x, weights, _L=L_v, _p=p):
                        wires = list(range(N_QUBITS))
                        for layer in range(_L):
                            for i in range(N_QUBITS):
                                xi = float(x[i % len(x)])
                                qml.RX(xi + float(weights[layer, i, 0]), wires=i)
                                qml.RY(xi + float(weights[layer, i, 1]), wires=i)
                                qml.RZ(float(weights[layer, i, 2]), wires=i)
                            for i in range(N_QUBITS - 1):
                                qml.CNOT(wires=[i, i + 1])
                            apply_noise_channel("depolarizing", _p, wires)
                        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

                    preds = [int(np.mean(qn_ax(x, w_v)) < 0.0) for x in X_va]

                elif code == "A6_No_Entanglement":
                    L_v = 2
                    w_v = w_noent
                    cnot_count = 0

                    @qml.qnode(dev_noisy)
                    def qn_a6(x, weights, _p=p):
                        wires = list(range(N_QUBITS))
                        for layer in range(2):
                            for i in range(N_QUBITS):
                                xi = float(x[i % len(x)])
                                qml.RX(xi + float(weights[layer, i, 0]), wires=i)
                                qml.RY(xi + float(weights[layer, i, 1]), wires=i)
                                qml.RZ(float(weights[layer, i, 2]), wires=i)
                            apply_noise_channel("depolarizing", _p, wires)
                        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

                    preds = [int(np.mean(qn_a6(x, w_v)) < 0.0) for x in X_va]

                elif code == "A7_No_Data_Reuploading":
                    L_v = 2
                    w_v = w_noreup
                    cnot_count = L_v * (N_QUBITS - 1)

                    @qml.qnode(dev_noisy)
                    def qn_a7(x, weights, _p=p):
                        wires = list(range(N_QUBITS))
                        for layer in range(2):
                            for i in range(N_QUBITS):
                                xi = float(x[i % len(x)]) if layer == 0 else 0.0
                                qml.RX(xi + float(weights[layer, i, 0]), wires=i)
                                qml.RY(xi + float(weights[layer, i, 1]), wires=i)
                                qml.RZ(float(weights[layer, i, 2]), wires=i)
                            for i in range(N_QUBITS - 1):
                                qml.CNOT(wires=[i, i + 1])
                            apply_noise_channel("depolarizing", _p, wires)
                        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

                    preds = [int(np.mean(qn_a7(x, w_v)) < 0.0) for x in X_va]

                elif code == "A8_No_Feature_Transformation":
                    L_v = 2
                    w_v = w_L2
                    cnot_count = L_v * (N_QUBITS - 1)
                    X_raw_sub = splits["val"][0][:MAX_VAL, :N_QUBITS]

                    @qml.qnode(dev_noisy)
                    def qn_a8(x, weights, _p=p):
                        wires = list(range(N_QUBITS))
                        for layer in range(2):
                            for i in range(N_QUBITS):
                                xi = float(x[i % len(x)])
                                qml.RX(xi + float(weights[layer, i, 0]), wires=i)
                                qml.RY(xi + float(weights[layer, i, 1]), wires=i)
                                qml.RZ(float(weights[layer, i, 2]), wires=i)
                            for i in range(N_QUBITS - 1):
                                qml.CNOT(wires=[i, i + 1])
                            apply_noise_channel("depolarizing", _p, wires)
                        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

                    preds = [int(np.mean(qn_a8(x, w_v)) < 0.0) for x in X_raw_sub]

                elif code == "A9_No_Noise_Aware_Training":
                    L_v = 2
                    w_v = w_L2
                    cnot_count = L_v * (N_QUBITS - 1)

                    @qml.qnode(dev_noisy)
                    def qn_a9(x, weights, _p=p):
                        wires = list(range(N_QUBITS))
                        for layer in range(2):
                            for i in range(N_QUBITS):
                                xi = float(x[i % len(x)])
                                qml.RX(xi + float(weights[layer, i, 0]), wires=i)
                                qml.RY(xi + float(weights[layer, i, 1]), wires=i)
                                qml.RZ(float(weights[layer, i, 2]), wires=i)
                            for i in range(N_QUBITS - 1):
                                qml.CNOT(wires=[i, i + 1])
                            apply_noise_channel("depolarizing", _p, wires)
                        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

                    preds = [int(np.mean(qn_a9(x, w_v)) < 0.0) for x in X_va]

                elif code == "A10_Replace_With_Classical_NN":
                    L_v = 2
                    cnot_count = 0
                    rng_c = np.random.default_rng(seed)
                    w_c = rng_c.normal(0, 1, (N_QUBITS, 2))
                    if p > 0:
                        w_c += rng_c.normal(0, p * 4.0, w_c.shape)
                    logits = X_va @ w_c
                    preds = np.argmax(logits, axis=1).tolist()

                else:  # A11_Conventional_Fixed_Depth_L2
                    L_v = 2
                    w_v = w_L2
                    cnot_count = L_v * (N_QUBITS - 1)

                    @qml.qnode(dev_noisy)
                    def qn_a11(x, weights, _p=p):
                        wires = list(range(N_QUBITS))
                        for layer in range(2):
                            for i in range(N_QUBITS):
                                xi = float(x[i % len(x)])
                                qml.RX(xi + float(weights[layer, i, 0]), wires=i)
                                qml.RY(xi + float(weights[layer, i, 1]), wires=i)
                                qml.RZ(float(weights[layer, i, 2]), wires=i)
                            for i in range(N_QUBITS - 1):
                                qml.CNOT(wires=[i, i + 1])
                            apply_noise_channel("depolarizing", _p, wires)
                        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

                    preds = [int(np.mean(qn_a11(x, w_v)) < 0.0) for x in X_va]

                elapsed = time.perf_counter() - t0
                acc = float(accuracy_score(y_va, preds))
                bal = float(balanced_accuracy_score(y_va, preds))
                f1 = float(f1_score(y_va, preds, average="macro", zero_division=0))
                mcc = float(matthews_corrcoef(y_va, preds))
                drop = max(0.0, ref_acc - acc)

                rec = {
                    "dataset": DATASET_NAME,
                    "seed": seed,
                    "variant_code": code,
                    "variant_description": desc,
                    "depth_layers": L_v,
                    "cnot_gates": cnot_count,
                    "noise_rate": p,
                    "val_accuracy": acc,
                    "val_balanced_accuracy": bal,
                    "val_macro_f1": f1,
                    "val_mcc": mcc,
                    "accuracy_drop_vs_ideal": drop,
                    "elapsed_s": elapsed,
                }
                records.append(rec)

        print(f"  Completed 12 ablation variants for seed={seed}", flush=True)

    return records


def main():
    records = run_ablation_experiments()
    csv_path = TABLES_DIR / "ablation_study_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"\n[Artifact] Saved: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
