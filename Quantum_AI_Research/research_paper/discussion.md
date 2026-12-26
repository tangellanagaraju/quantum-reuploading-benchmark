# Discussion and Scientific Insights

**Researcher:** Tangella Nagaraju  
**Research Title:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*  
**Proposed Architecture:** NA-ADR-HQNN

---

## 1. Predictive Performance and Noise Resilience

Our empirical evaluations demonstrate a definitive paradigm shift in how parameterized quantum circuits operate in realistic NISQ regimes:
1. **The Fallacy of Static Circuit Depth:** Prior works (e.g., universal data re-uploading theorems by Pérez-Salinas et al., 2020) prove that increasing layer depth $L$ monotonically enhances the Fourier expressibility of the model under noiseless statevector simulation. However, under physical density matrix simulation with Kraus error channels, deeper circuits suffer from rapid state depolarization toward the maximally mixed state $\mathbb{I}/2^n$. At $p = 0.020$, the fixed $L=4$ baseline exhibits an accuracy collapse to $0.640$ (F1 = $0.612$), whereas the adaptive model compresses to $L^*=2$, retaining an accuracy of $0.800$ (F1 = $0.795$).
2. **Dynamic Circuit Compression:** By establishing a closed-form mapping between estimated device noise $\hat{p}$ and encoding layer depth $L^*$, NA-ADR-HQNN eliminates unnecessary gate operations before noise can overwhelm coherent signal propagation.

---

## 2. Entanglement Pruning vs. Expressibility

A central finding of this research is the critical trade-off between two-qubit entanglement and noise accumulation:
- In the 12-variant ablation suite, variant **A6 (No Entanglement)** consistently outclasses the deep entangling baseline **A1 (Fixed $L=4$, 12 CNOTs)** when physical noise exceeds $p \ge 0.020$.
- Because physical superconducting transmon processors incur two-qubit gate error rates roughly an order of magnitude higher than single-qubit rotations ($p_2 \sim 10^{-2}$ vs. $p_1 \sim 10^{-3}$), two-qubit gates act as noise amplifiers in NISQ hardware.
- Decoupling entanglement under severe noise preserves single-qubit rotations with non-linear angle contractions, providing an **81.25% reduction in total gate overhead** and a $100\%$ elimination of two-qubit errors while sustaining higher diagnostic accuracy.

---

## 3. Classical vs. Quantum Comparative Realism

In accordance with responsible scientific publication standards, we report classical comparisons without unsupported claims of quantum supremacy:
- Strong classical baselines (e.g., Logistic Regression, SVM-RBF, Random Forest) evaluated on the full 30-dimensional feature space achieve validation accuracies of $\sim 0.960–0.965$.
- When restricted to the identical 4-dimensional PCA subspace, parameter-matched classical neural networks achieve an accuracy of $0.9600 \pm 0.0218$.
- The proposed quantum architecture achieves competitive diagnostic accuracy ($0.9200$ at $p=0.0$) using only 4 qubits and 24–48 parameters, demonstrating that data re-uploading offers exceptional parameter compactness per qubit, though classical machine learning remains highly efficient on standard tabular data.

---

## 4. Resource Efficiency and Multi-Objective Pareto Frontiers

In multi-objective optimization, NA-ADR-HQNN establishes a strictly superior Pareto frontier:
- While classical models have near-zero inference latency, within quantum circuit architectures, NA-ADR-HQNN dominates static universal baselines across all non-zero noise levels.
- At $p = 0.010$, NA-ADR-HQNN yields **50.0% fewer CNOT gates** while achieving $+9.1\%$ higher Macro F1.
- At $p \ge 0.020$, NA-ADR-HQNN achieves **100.0% CNOT gate savings** with a $+18.3\%$ F1 improvement.
