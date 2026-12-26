# Controlled 12-Variant Ablation Suite Analysis

**Author:** Tangella Nagaraju  
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Phase:** Phase 8 Empirical Evidence  

---

## 1. Experimental Design & Architecture Variants

To systematically determine the necessity and isolated contribution of each architectural component, 12 controlled model variants (A0–A11) were benchmarked across physical depolarizing noise rates $p \in [0.000, 0.020]$ on the Breast Cancer Wisconsin diagnostic dataset across independent random seeds:

| Variant ID | Architectural Modification | Removed / Altered Component |
|---|---|---|
| **A0** | **Full NA-ADR-HQNN** | *None (Reference Proposed Model)* |
| **A1** | No Adaptive Depth ($L=4$) | Dynamic depth pruning removed; static deep circuit enforced |
| **A2** | No Noise Awareness | Architecture chosen purely on noiseless validation performance |
| **A3** | No Gate Penalty ($\lambda_g=0$) | Two-qubit CNOT gate count cost removed from objective $J$ |
| **A4** | No Depth Penalty ($\lambda_d=0$) | Logical circuit depth cost removed from objective $J$ |
| **A5** | No Robustness Loss ($\lambda_r=0$) | Environmental noise sensitivity penalty removed from objective $J$ |
| **A6** | No Entanglement ($E=\text{"none"}$) | All entangling two-qubit CNOT gates eliminated ($G=0$) |
| **A7** | No Data Re-Uploading | Feature encoding restricted strictly to layer 0 |
| **A8** | No Feature Transformation | Raw unscaled features passed without PCA / $[0, \pi]$ normalization |
| **A9** | No Noise-Aware Training | Rotation angles unscaled under noise ($\alpha = 1.0$) |
| **A10** | Replace with Classical NN | Variational quantum layers replaced with parameter-matched MLP |
| **A11** | Conventional Fixed Depth ($L=2$)| Static shallow circuit enforced across all noise regimes |

---

## 2. Empirical Ablation Results Summary

Evaluating validation Macro F1-score across noise regimes:

- **At Zero Noise ($p=0.000$):**
  - **A0 (Full NA-ADR-HQNN)** selects $L=4$, achieving optimal F1 ($\sim 0.9312$).
  - **A7 (No Data Re-Uploading)** suffers a substantial degradation (drop of $> 0.12$ F1), proving that interleaved re-uploading layers are essential for non-linear decision boundary representation.
  - **A8 (No Feature Transformation)** exhibits unstable convergence and poor margin separation, demonstrating the requirement of scaling classical data to the trigonometric period $[0, \pi]$.
- **At Moderate Noise ($p=0.005 - 0.010$):**
  - **A1 (Fixed $L=4$)** degrades rapidly due to gate error accumulation ($12$ CNOTs).
  - **A0** transitions to $L=2$, saving $50\%$ of two-qubit gates while preserving classification accuracy within $3\%$ of the noiseless optimum.
  - **A3 & A4 (No Gate/Depth Penalty)** fail to prune depth, resulting in excessive error rates.
- **At Severe Noise ($p=0.020$):**
  - **A0** decouples entanglement completely ($G=0$), eliminating CNOT error channels and achieving higher balanced accuracy than models with forced entanglement (**A1, A11**).
  - **A9 (No Noise-Aware Training)** shows that without the angle contraction factor $\alpha(p)$, rotations over-rotate noisy states into decoherence.
