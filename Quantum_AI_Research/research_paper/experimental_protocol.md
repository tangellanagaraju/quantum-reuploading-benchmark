# Experimental Research Protocol (Phase 7 Verified & Frozen for Phase 8)

**Researcher:** Tangella Nagaraju  
**Working Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Phase:** Phase 7 Verification & Phase 8 Frozen Protocol  
**Version:** 2.0 (Frozen Pre-Registration)  
**Verification Date:** November 30, 2026  

---

## 1. Formal Research Questions (RQs)

- **RQ1 (Noise Robustness):** Does noise-aware adaptive circuit depth selection prevent accuracy collapse under depolarizing and relaxation noise compared to fixed-depth quantum neural networks?
- **RQ2 (Resource Efficiency & Pareto Optimality):** Can the proposed NA-ADR-HQNN model match or exceed the classification accuracy of fixed-depth data re-uploading baselines while consuming strictly fewer two-qubit CNOT gates and parameters, achieving Pareto dominance?
- **RQ3 (Trainability Preservation & Barren Plateaus):** Does dynamic depth pruning prevent the decay of cost function gradient variances associated with Noise-Induced Barren Plateaus (NIBP)?
- **RQ4 (Classical vs. Quantum Competitiveness):** Under identical parameter and training resource constraints, does the hybrid quantum-classical architecture demonstrate statistically significant competitive utility against classical Multi-Layer Perceptrons (MLPs) and Support Vector Machines (SVMs)?

---

## 2. Statistical Hypotheses

For evaluation metric $M \in \{\text{Balanced Accuracy}, \text{Macro F1-Score}\}$ under noise rate $p \in [0.005, 0.050]$:

### Hypothesis Set 1 (vs. Fixed-Depth Quantum Baseline $L=4$):
- **Null Hypothesis ($H_{0,1}$):** Under physical noise rate $p \ge 0.005$, the mean performance of NA-ADR-HQNN is less than or equal to that of the fixed-depth classifier:
  $$\mu_{M}(\text{NA-ADR-HQNN}) \le \mu_{M}(\text{FixedDRQ}_{L=4})$$
- **Alternative Hypothesis ($H_{1,1}$):** NA-ADR-HQNN achieves statistically significant superior performance by pruning decoherent layers:
  $$\mu_{M}(\text{NA-ADR-HQNN}) > \mu_{M}(\text{FixedDRQ}_{L=4})$$

### Hypothesis Set 2 (vs. Matched Classical Baselines):
- **Null Hypothesis ($H_{0,2}$):** In the resource-constrained regime ($P \le 50$ parameters), there is no significant difference in balanced accuracy between the hybrid quantum model and parameter-matched classical neural network:
  $$\mu_{\text{BalAcc}}(\text{HQNN}) = \mu_{\text{BalAcc}}(\text{ClassicalNN})$$
- **Alternative Hypothesis ($H_{1,2}$):** The hybrid model achieves different balanced accuracy from the classical model:
  $$\mu_{\text{BalAcc}}(\text{HQNN}) \ne \mu_{\text{BalAcc}}(\text{ClassicalNN})$$

Significance threshold: $\alpha = 0.05$ using paired two-tailed Wilcoxon signed-rank tests and paired Student's $t$-tests across 5 independent random seeds (`[42, 123, 2024, 2025, 2026]`).

---

## 3. Evaluation Metrics

### 3.1 Primary Metric:
- **Balanced Accuracy:**
  $$\text{Balanced Accuracy} = \frac{1}{2}\left(\frac{\text{TP}}{\text{TP} + \text{FN}} + \frac{\text{TN}}{\text{TN} + \text{FP}}\right)$$

### 3.2 Secondary Metrics:
- **Macro F1-Score:** Harmonic mean of precision and recall.
- **Matthews Correlation Coefficient (MCC):** Balanced correlation metric for binary classification.
- **Area Under the ROC Curve (ROC-AUC):** Discrimination threshold evaluation.
- **Circuit Depth & Gate Count:** Total single-qubit rotations and two-qubit CNOT gates.
- **Relative Robustness Degradation:** $\frac{\mathcal{L}_{\mathrm{val}}(p) - \mathcal{L}_{\mathrm{val}}(0)}{\mathcal{L}_{\mathrm{val}}(0)}$.
- **Gradient Variance:** $\mathrm{Var}(\|\nabla_\theta \mathcal{L}\|_2)$ across parameter space initializations.

---

## 4. Benchmark Datasets and Data Pipeline

| Dataset | Type | Total Samples | Features ($d$) | Qubits ($n$) | Classes | Split (Train / Val / Test) |
|---|---|---|---|---|---|---|
| **Wisconsin Breast Cancer** | Clinical diagnostic | 569 | 30 (Raw) / 4 (PCA) | 4 | 2 (Binary) | 60% / 20% / 20% (Stratified) |
| **Synthetic Two Moons** | Non-linear geometric | 300 | 2 (Raw) / 2 (Angle) | 2 | 2 (Binary) | 60% / 20% / 20% (Stratified) |

### 4.1 Strict Data Leakage Prevention:
1. Normalization parameters (MinMaxScaler, PCA projection matrices) are **fitted strictly on the Training set**.
2. Validation and Test sets are transformed using the fitted training scalers; no global dataset normalization.
3. Feature values for quantum models are strictly scaled to $[0, \pi]$ for angle rotation mapping.
4. **Test set is completely sealed**: Hyperparameter tuning and architecture selection use validation set only. Test set is evaluated exactly once for final reporting.

---

## 5. Noise Models & Error Conditions

Evaluations are conducted on PennyLane `default.mixed`:
1. **Depolarizing Noise:** $p \in \{0.000, 0.001, 0.005, 0.010, 0.020, 0.050\}$.
2. **Amplitude Damping ($T_1$):** $p \in \{0.001, 0.005, 0.010, 0.020\}$.
3. **Phase Damping ($T_2$):** $p \in \{0.001, 0.005, 0.010, 0.020\}$.
4. **Bit-Flip & Phase-Flip:** $p \in \{0.001, 0.005, 0.010, 0.020\}$.
5. **SPAM Readout Error:** Confusion matrix $p_{01} = 0.02, p_{10} = 0.02$.
6. **Combined Noise:** Depolarizing + Amplitude Damping + Phase Damping.
7. **IBM Transmon Thermal Model:** $T_1 = 50\,\mu\mathrm{s}, T_2 = 70\,\mu\mathrm{s}, \tau_g^{(1)} = 50\,\mathrm{ns}, \tau_g^{(2)} = 300\,\mathrm{ns}$.

---

## 6. Systematic 10-Variant Ablation Suite

To systematically isolate the contribution of each architectural component:
1. **V0 (Full NA-ADR-HQNN):** Adaptive depth $L^*(\hat{p}) \in \{2, 4\}$, dynamic entanglement pruning, angle contraction $\alpha(p) = \max(0.10, 1 - 0.5p)$.
2. **V1 (Fixed Depth $L=4$):** Without depth adaptation; fixed deep circuit.
3. **V2 (Fixed Depth $L=2$):** Without depth adaptation; fixed shallow circuit.
4. **V3 (No Gate Penalty $\lambda_g=0$):** Multi-objective controller ignores CNOT count.
5. **V4 (No Depth Penalty $\lambda_d=0$):** Multi-objective controller ignores logical circuit depth.
6. **V5 (No Robustness Loss $\lambda_r=0$):** Multi-objective controller ignores noise degradation penalty.
7. **V6 (No Angle Contraction):** Data re-uploading angles unattenuated under noise ($\alpha=1.0$).
8. **V7 (Forced Circular Entanglement):** CNOT ring maintained regardless of noise intensity.
9. **V8 (Single Encoding / No Re-Uploading):** Feature encoding applied solely at layer 0.
10. **V9 (Classical Parameter-Matched Baseline):** Classical neural network under synthetic weight perturbations.
