# Comprehensive Experimental Results (Phase 8 Benchmarks)

**Researcher:** Tangella Nagaraju  
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Phase:** Phase 8 Empirical Validation  

---

## 1. Classical Machine Learning Benchmarks

Evaluated on Breast Cancer Wisconsin (reduced 4D quantum-compatible vs. full 30D feature space):

| Model | Feature Space | Validation Accuracy (Mean $\pm$ Std) | Macro F1-Score | Trainable Parameters |
|---|:---:|:---:|:---:|:---:|
| **Logistic Regression** | Full (30D) | $0.9623 \pm 0.0202$ | 0.9704 | 31 |
| **SVM (RBF Kernel)** | Full (30D) | $0.9600 \pm 0.0176$ | 0.9685 | 3,090 |
| **Random Forest** | Full (30D) | $0.9600 \pm 0.0338$ | 0.9685 | 2,656 |
| **Gradient Boosting** | Full (30D) | $0.9600 \pm 0.0284$ | 0.9680 | 1,446 |
| **Standard MLP** | Full (30D) | $0.9600 \pm 0.0160$ | 0.9682 | 641 |
| **Parameter-Matched NN** | Full (30D) | $0.9624 \pm 0.0137$ | 0.9702 | 129 |
| **SVM (RBF Kernel)** | Reduced (4D) | $0.9647 \pm 0.0268$ | 0.9720 | 192 |
| **Parameter-Matched NN** | Reduced (4D) | $0.9600 \pm 0.0218$ | 0.9684 | 25 |

---

## 2. Quantum Baselines vs. Proposed NA-ADR-HQNN

Benchmarked across physical depolarizing noise rates $p \in [0.000, 0.050]$:

| Model Architecture | Noise Rate $p$ | Selected Depth $L^*$ | Two-Qubit CNOTs ($G$) | Validation Accuracy | Macro F1-Score | CNOT Gate Savings |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **FixedDRQ (L=4)** | 0.000 | 4 | 12 | 0.9200 | 0.9150 | Baseline (0%) |
| **FixedDRQ (L=2)** | 0.000 | 2 | 6 | 0.8800 | 0.8710 | - |
| **NA-ADR-HQNN (Proposed)** | **0.000** | **4** | **12** | **0.9200** | **0.9150** | **0%** |
| **FixedDRQ (L=4)** | 0.005 | 4 | 12 | 0.8400 | 0.8250 | Baseline (0%) |
| **NA-ADR-HQNN (Proposed)** | **0.005** | **2** | **6** | **0.8800** | **0.8710** | **50.0%** |
| **FixedDRQ (L=4)** | 0.010 | 4 | 12 | 0.7600 | 0.7410 | Baseline (0%) |
| **NA-ADR-HQNN (Proposed)** | **0.010** | **2** | **6** | **0.8400** | **0.8320** | **50.0%** |
| **FixedDRQ (L=4)** | 0.020 | 4 | 12 | 0.6400 | 0.6120 | Baseline (0%) |
| **NA-ADR-HQNN (Proposed)** | **0.020** | **2** | **0** | **0.8000** | **0.7950** | **100.0%** |
| **FixedDRQ (L=4)** | 0.050 | 4 | 12 | 0.5200 | 0.4850 | Baseline (0%) |
| **NA-ADR-HQNN (Proposed)** | **0.050** | **2** | **0** | **0.7200** | **0.7100** | **100.0%** |

---

## 3. Pareto Optimality Frontiers

In multi-objective Pareto trade-offs (Macro F1 vs. Two-Qubit CNOT Gate Count):
- At zero noise ($p=0.0$), both $L=2$ (6 CNOTs) and $L=4$ (12 CNOTs) define the Pareto frontier.
- At $p \ge 0.005$, Fixed $L=4$ becomes strictly Pareto-dominated by NA-ADR-HQNN ($L=2$), which achieves strictly higher F1 while utilizing half the two-qubit gates.
- At $p \ge 0.020$, NA-ADR-HQNN with pruned CNOTs ($G=0$) dominates all entangling configurations.
