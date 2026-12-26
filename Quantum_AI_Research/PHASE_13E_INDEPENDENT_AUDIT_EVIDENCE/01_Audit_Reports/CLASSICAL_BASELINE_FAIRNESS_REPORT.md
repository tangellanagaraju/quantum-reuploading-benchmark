# Classical Baseline Fairness & Pipeline Audit Report (Phase 13E — Priority 5)

**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Audit Date:** 2026-12-02  
**Inspected Modules:**  
- [scripts/run_full_revalidation_v3_1.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/scripts/run_full_revalidation_v3_1.py)  
- [src/classical_models/rff_baseline.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/classical_models/rff_baseline.py)  
- [src/classical_models/svm_baseline.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/classical_models/svm_baseline.py)  
- [src/classical_models/random_forest.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/classical_models/random_forest.py)  
- [src/classical_models/mlp.py](file:///c:/Users/Dell/OneDrive/Desktop/Quantum_AI_Research/src/classical_models/mlp.py)

---

## 1. Exact Pipeline & Tuning Budget Differences Found in Protocol v3.1

Although all seven classical comparators were trained on identical `X_train` and evaluated on identical `X_val` partitions across `420` frozen `v3_1` records (`results_v3_1/full_classical_baselines_v3_1.csv`), code inspection uncovered **two methodological asymmetries** that were **NOT** silently patched into frozen `v3_1` outputs:

| Model (`v3_1`) | Feature Spaces | Trainable Params | Hyperparameter Tuning Used in `v3_1` | Preprocessing Leak Scope Inside Inner CV | Exact Code Finding |
|---|---|---:|---|---|---|
| `DummyMajority` | Full & Reduced | `0` | None | None | Majority class baseline (`0.386` BC, `0.333` Moons/Circles). |
| `LogisticRegression` | Full & Reduced | `31` / `5` / `3` | Default L2 (`C=1.0`) | `preprocess_features` on full `X_train` (no inner CV) | Linear ceiling (`0.9687` Full BC, `0.4442` Circles, `0.8874` Moons). |
| **`SVM_RBF`** | Full & Reduced | Non-parametric (`-1`) | **Untuned default `SVC(kernel="rbf", C=1.0, gamma="scale")`** (`tune_svm` unused!) | None | Whereas historical `scripts/run_baselines.py` called `tune_svm` (`svm_baseline.py`), `run_full_revalidation_v3_1.py` instantiated fixed default `SVC`. |
| `RandomForest` | Full & Reduced | Non-parametric (`-1`) | Fixed `n_estimators=100, max_depth=5` (`tune_random_forest` unused) | None | Fixed depth-5 forest (`0.9466` Full BC, `0.9750` Circles, `0.9499` Moons). |
| `CompactMLP` | Full & Reduced | `193/37/25` | Fixed `(6,)` hidden layer, Adam `0.01`, 300 max iter | None | Parameter-matched classical neural baseline (`0.9264` BC Reduced, `0.6105` Circles Reduced). |
| `StandardMLP` | Full & Reduced | `1025/193/129` | Fixed `(32,)` hidden layer, Adam `0.01`, 300 max iter | None | Larger classical MLP (`0.9671` BC Full, `0.9699` Circles Full). |
| **`Tuned_RFF`** | Full & Reduced | `51` (`RBFSampler(50)+LogReg`) | **20 Optuna trials**, 5-fold `StratifiedKFold` inside `X_train` | **Outer `StandardScaler` -> `PCA` -> `MinMaxScaler(0, pi)` fit once on all `X_train` before 5-fold inner CV** | Inner CV validation folds share training-split scaling/PCA summary statistics rather than fitting `StandardScaler`/`PCA`/`MinMaxScaler` inside each inner fold. |

---

## 2. Quantified Validation-Only Diagnostic (Fold-Local `sklearn.pipeline.Pipeline`)

Without touching held-out `X_test`, we ran an independent validation diagnostic (`diag_priority5_pipeline.py`, `10` seeds) wrapping fold-local `[StandardScaler, (PCA if Reduced BC), MinMaxScaler(0, pi)]` strictly inside `sklearn.pipeline.Pipeline` with 5-fold `StratifiedKFold` CV (`20` Optuna trials per model inside `X_train`) for both `Pipeline_Tuned_SVM_RBF` and `Pipeline_FoldLocal_Tuned_RFF`:

| Dataset & Feature Space | Frozen `v3_1` `SVM_RBF` (Untuned) | Diagnostic `Pipeline_Tuned_SVM_RBF` (Fold-Local CV) | Frozen `v3_1` `Tuned_RFF` | Diagnostic `Pipeline_FoldLocal_Tuned_RFF` | Assessment |
|---|---:|---:|---:|---:|---|
| `breast_cancer` (`Full_Features`) | `0.9697 ± 0.0124` | `0.9622 ± 0.0160` | `0.9649 ± 0.0185` | `0.9630 ± 0.0159` | Minimal inner-CV leak effect (`-0.0019` on RFF); default `SVM_RBF` already near-optimal on `BC`. |
| `breast_cancer` (`Reduced_Features`) | `0.9601 ± 0.0227` | `0.9534 ± 0.0209` | `0.9583 ± 0.0245` | `0.9621 ± 0.0174` | Fold-local Pipeline RFF matches/slightly beats frozen RFF (`+0.0039`). |
| `circles` (`Reduced_Features`) | `0.9900 ± 0.0175` | `0.9850 ± 0.0211` | `0.9900 ± 0.0175` | `0.9850 ± 0.0211` | Near-ceiling (`~0.985–0.990`) across all kernel/RFF configs. |
| **`moons` (`Reduced_Features`)** | **`0.9624 ± 0.0318`** | **`0.9824 ± 0.0266`** | `0.9800 ± 0.0231` | `0.9724 ± 0.0220` | **Untuned default `SVC` under-performed by `-0.0200` on Two Moons**, whereas tuned `Pipeline_Tuned_SVM_RBF` reaches `0.9824` (matching `FixedDRQ_L4` `0.9825`). |

---

## 3. Fairness Interpretation & Proposed `Pipeline` Protocol

1. **No False Quantum Advantage Risk in Current Frozen Results:** Even with untuned `SVM_RBF`, `Tuned_RFF` (`0.9583` BC Reduced, `0.9900` Circles Reduced, `0.9800` Moons Reduced) and Full-Feature classical models (`0.9697` SVM on BC) already outperform or match our compact quantum circuits (`0.9126–0.9416` BC, `0.9850–0.9875` Circles, `0.9172–0.9825` Moons). Notice also that `CompactMLP` (`37/25` params) struggles on `Reduced_Features` `circles` (`0.6105`) because a single 6-unit ReLU MLP without Fourier/RBF basis underfits radial decision boundaries at 25 parameters, whereas `Tuned_RFF` (`51` params) achieves `0.9900`.
2. **Disclosure Requirement:** Any reporting of frozen `v3_1` `SVM_RBF` and `RandomForest` MUST explicitly state they used fixed default/preset hyperparameters (`C=1.0, gamma="scale"` and `n_estimators=100, max_depth=5`), while `Tuned_RFF` used 20-trial 5-fold Optuna search over training features scaled once per outer split.
3. **Exact Recommended Protocol Replacement (If Re-Tuning Is Approved Prior to Final Test):**
```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

steps = [("scaler", StandardScaler())]
if reduce_dims:
    steps.append(("pca", PCA(n_components=n_qubits, random_state=42)))
steps.append(("angles", MinMaxScaler((0.0, np.pi))))
pipe_rff = Pipeline(steps + [("rff", RBFSampler(n_components=50, gamma=gamma, random_state=seed)), ("clf", LogisticRegression(C=c, max_iter=1000, random_state=seed))])
pipe_svm = Pipeline(steps + [("clf", SVC(C=c, kernel="rbf", gamma=gamma, probability=True, random_state=seed))])
```
Every inner `StratifiedKFold` CV split fits `StandardScaler`, `PCA`, and `MinMaxScaler` strictly inside that fold's training indices, eliminating any shared preprocessing leakage.
