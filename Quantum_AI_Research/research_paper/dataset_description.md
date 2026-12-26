# Dataset Engineering & Benchmark Descriptions

**Research Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Author:** Tangella Nagaraju  

---

## 1. Overview and Design Rationale

In benchmarking Quantum Machine Learning (QML) models against classical counterparts, dataset selection and feature scaling dictate whether empirical comparisons are scientifically valid. Following the recommendations of Bowles et al. (2024), we evaluate models across both low-dimensional geometric datasets where non-linear boundaries test quantum expressibility, and real-world high-dimensional tabular datasets where feature compression and noise resilience are paramount.

---

## 2. Benchmark Dataset Registry

| Dataset Name | Domain / Type | Source | License | Total Samples ($N$) | Raw Features ($d$) | Classes | Target Encoding | Class Distribution | Missing Values | Outliers / Characteristics |
|---|---|---|---|:---:|:---:|:---:|---|---|:---:|---|
| **Wisconsin Breast Cancer** | Clinical Oncology | UCI ML / Scikit-Learn | CC BY 4.0 | 569 | 30 | 2 | 0: Malignant, 1: Benign | 37% Malignant, 63% Benign | 0 | Multi-scale continuous features; radius, area, concavity |
| **Two Moons** | Non-linear Geometry | Scikit-Learn Synthetic | BSD-3 | 200 | 2 | 2 | 0: Moon A, 1: Moon B | 50% / 50% (Balanced) | 0 | Interlocking non-convex manifolds; noise $\sigma=0.15$ |
| **Make Circles** | Radial Non-linear | Scikit-Learn Synthetic | BSD-3 | 200 | 2 | 2 | 0: Outer, 1: Inner | 50% / 50% (Balanced) | 0 | Concentric circles; linearly non-separable; factor=0.5 |
| **Fisher's Iris** | Morphology | UCI ML / Scikit-Learn | Public Domain | 100 | 4 | 2 | 0: Setosa, 1: Versicolor | 50% / 50% (Balanced) | 0 | Direct 4-qubit feature mapping ($d=4$) |
| **Wine Recognition** | Chemistry | UCI ML / Scikit-Learn | CC BY 4.0 | 130 | 13 | 2 | 0: Cultivar 1, 1: Cultivar 2 | 59 Cultivar 1, 71 Cultivar 2 | 0 | High inter-feature correlations ($13 \to 4$ PCA) |
| **Sonar** | Acoustic Signal | UCI ML / OpenML | CC BY 4.0 | 208 | 60 | 2 | 0: Rock, 1: Mine | 97 Rock, 111 Mine | 0 | High-dimensional spectral returns ($60 \to 4$ PCA) |

---

## 3. Preprocessing Protocol & Zero Data Leakage Enforcement

### 3.1 Stratified Partitioning:
- **Partition Ratio:** 70% Training, 15% Validation, 15% Testing.
- **Stratification:** Stratified by class labels to guarantee that minority class proportions remain invariant across train, validation, and test splits.
- **Reproducible Seeds:** Fixed random seeds `[42, 123, 2024, 2025, 2026]`.

### 3.2 Feature Normalization and Quantum Angle Scaling:
1. **Classical Standard Scaling:** Zero-mean, unit-variance standardization:
   $$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
   Parameters $\mu_{\text{train}}$ and $\sigma_{\text{train}}$ are **computed solely on the training partition**.
2. **Principal Component Analysis (PCA):** High-dimensional features ($d > 4$) are projected to $k=4$ components (matching the 4-qubit quantum circuit):
   $$\mathbf{X}_{\text{reduced}} = (\mathbf{X}_{\text{std}} - \bar{\mathbf{x}}_{\text{train}})\mathbf{W}_{\text{train}}$$
   The projection matrix $\mathbf{W}_{\text{train}}$ is fitted strictly on the training partition.
3. **Quantum-Compatible Angle Scaling:** Rotation gates ($R_X, R_Y, R_Z$) operate on angular domains. To prevent periodic phase wrapping at $2\pi$, features are mapped to $[0, \pi]$:
   $$\theta_j = \pi \cdot \frac{x_j - \min(x_{j, \text{train}})}{\max(x_{j, \text{train}}) - \min(x_{j, \text{train}})}$$
   Validation and test data are transformed using the training extrema.
4. **Sealed Test Partitions:** The test split is held completely isolated from model training and hyperparameter search.
