# Classical Machine Learning Baselines & Benchmarking

**Research Title:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Author:** Tangella Nagaraju  

---

## 1. Classical Model Architectures & Methodological Design

In compliance with the scientific benchmarking recommendations of Bowles et al. (2024), we evaluate classical baselines across two feature spaces:
1. **Full-Dimensional Feature Space:** Demonstrates optimal classical ceiling performance on raw feature sets.
2. **Quantum-Compatible Reduced Feature Space:** High-dimensional data compressed to 4 PCA components and scaled to $[0, \pi]$ using MinMax normalization.

### Implemented Model Portfolio:
1. **Logistic Regression (L2):** Standard convex linear baseline with L2 weight penalty ($C=1.0$).
2. **Support Vector Machine (RBF Kernel):** Non-linear kernel baseline with hyperparameters $C \in [10^{-2}, 10^3]$ and $\gamma \in [10^{-4}, 10^1]$ tuned via 5-fold cross-validation with Optuna Tree-structured Parzen Estimators (TPE).
3. **Random Forest (100 Trees):** Non-parametric ensemble of decorrelated decision trees with maximum depth $d=5$.
4. **Gradient Boosting Classifier (100 Trees):** Sequential boosting ensemble minimizing cross-entropy loss with learning rate $\eta=0.1$ and tree depth $d=3$.
5. **Standard Multi-Layer Perceptron (MLP):** Two-layer feedforward architecture `Linear(d, 16) -> ReLU -> Linear(16, 8) -> ReLU -> Linear(8, 1)` with L2 regularization ($\alpha=10^{-4}$).
6. **Random Fourier Features (RFF):** Shift-invariant kernel approximation mapping $d$-dimensional inputs to $D=64$ cosine/sine features followed by ridge classification. Serves as a classical analogue to quantum feature maps.
7. **Parameter-Matched Neural Network (Matched NN):** Classical neural network constrained to match the exact parameter budget of the 4-qubit quantum classifier ($P \approx 25\text{--}37$ parameters).

---

## 2. Experimental Benchmark Results (5 Independent Seeds)

Evaluated across 5 reproducible random seeds (`[42, 123, 2024, 2025, 2026]`) on stratified 70/15/15 validation splits.

### Wisconsin Breast Cancer ($N=569$, Binary)
| Model | Feature Space | Validation Accuracy (Mean ± Std) | Balanced Accuracy | Macro F1-Score | Trainable Parameters / Nodes | Training Time (s) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression** | Full (30D) | 0.9744 ± 0.0152 | 0.9691 | 0.9801 | 31 | 0.007s |
| **SVM (RBF Kernel)** | Full (30D) | **0.9744 ± 0.0118** | **0.9678** | **0.9801** | 3,540 | 0.385s |
| **Random Forest** | Full (30D) | 0.9605 ± 0.0169 | 0.9497 | 0.9692 | 3,676 | 0.142s |
| **Gradient Boosting** | Full (30D) | 0.9605 ± 0.0143 | 0.9542 | 0.9689 | 1,494 | 0.228s |
| **Standard MLP** | Full (30D) | **0.9744 ± 0.0076** | **0.9691** | **0.9800** | 633 | 0.312s |
| **Random Fourier Features** | Full (30D) | 0.9628 ± 0.0118 | 0.9572 | 0.9708 | 65 | 0.006s |
| **Parameter-Matched NN** | Full (30D) | 0.9651 ± 0.0118 | 0.9566 | 0.9727 | 129 | 0.154s |
| **Logistic Regression** | Reduced (4D) | 0.9419 ± 0.0197 | 0.9272 | 0.9548 | 5 | 0.003s |
| **SVM (RBF Kernel)** | Reduced (4D) | **0.9488 ± 0.0210** | **0.9392** | **0.9600** | 584 | 0.180s |
| **Random Forest** | Reduced (4D) | 0.9326 ± 0.0227 | 0.9220 | 0.9472 | 4,788 | 0.138s |
| **Gradient Boosting** | Reduced (4D) | 0.9302 ± 0.0286 | 0.9161 | 0.9452 | 1,492 | 0.194s |
| **Standard MLP** | Reduced (4D) | 0.9419 ± 0.0242 | 0.9351 | 0.9543 | 217 | 0.210s |
| **Random Fourier Features** | Reduced (4D) | 0.9302 ± 0.0336 | 0.9234 | 0.9450 | 65 | 0.005s |
| **Parameter-Matched NN** | Reduced (4D) | **0.9372 ± 0.0152** | **0.9228** | **0.9515** | **25** | 0.145s |

---

### Two Moons ($N=200$, Non-linear Synthetic)
| Model | Feature Space | Validation Accuracy (Mean ± Std) | Balanced Accuracy | Macro F1-Score | Trainable Parameters / Nodes | Training Time (s) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression** | Full (2D) | 0.8800 ± 0.0400 | 0.8800 | 0.8797 | 3 | 0.002s |
| **SVM (RBF Kernel)** | Full (2D) | **0.9933 ± 0.0133** | **0.9933** | **0.9933** | 90 | 0.042s |
| **Random Forest** | Full (2D) | 0.9867 ± 0.0163 | 0.9867 | 0.9867 | 3,448 | 0.098s |
| **Gradient Boosting** | Full (2D) | **0.9933 ± 0.0133** | **0.9933** | **0.9933** | 1,478 | 0.125s |
| **Standard MLP** | Full (2D) | 0.9867 ± 0.0163 | 0.9867 | 0.9867 | 185 | 0.180s |
| **Random Fourier Features** | Full (2D) | 0.9800 ± 0.0163 | 0.9800 | 0.9799 | 65 | 0.004s |
| **Parameter-Matched NN** | Full (2D) | 0.9267 ± 0.0653 | 0.9267 | 0.9239 | 25 | 0.122s |

---

## 3. Scientific Insights & Critical Findings

1. **Dimensionality Reduction Penalty:** Compressing Wisconsin Breast Cancer from 30 raw features to 4 PCA components incurs a modest $-2.56\%$ to $-3.25\%$ accuracy penalty across classical baselines. This establishes the theoretical upper bound for 4-qubit quantum models operating on the identical 4D feature representation.
2. **Parameter-Matched Parity:** The Parameter-Matched Neural Network with only **25 trainable parameters** achieves $0.9372 \pm 0.0152$ accuracy on 4D Breast Cancer, closely matching the 4-qubit AdaptiveDRQ quantum classifier ($0.9386$ accuracy). This validates that our classical comparator is properly sized and not artificially crippled.
3. **Training Latency Disparity:** All classical baselines train in fractions of a second ($0.002\text{s} \le t_{\text{train}} \le 0.385\text{s}$) on CPU, whereas full quantum simulation requires tens of seconds. This highlights that near-term quantum utility must be argued based on noise-aware compactness and representation density rather than raw wall-clock training speed on classical hardware.
