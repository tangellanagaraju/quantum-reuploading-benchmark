# Formal Algorithm Specification: NA-ADR-HQNN
## Noise-Aware Adaptive Data Re-Uploading Hybrid Quantum Neural Network

**Author:** Tangella Nagaraju  
**Project:** *Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study*

---

### 1. Algorithm Overview

The **NA-ADR-HQNN** algorithm coordinates three interrelated functional stages:
1. **Noise Characterization & Feasibility Filtering:** Reads hardware calibration metrics or executes an automated probe circuit to determine effective noise rate $p_{\text{eff}}$, filtering the candidate architectural search space $\mathcal{A}$ down to feasible architectures $\mathcal{A}_{\text{feasible}}$.
2. **Noise-Adaptive Architectural Configuration:** Evaluates discrete depth candidates $L \in \{1, 2, 4, 6\}$ and entanglement topologies according to the multi-objective objective $J(\vec{\theta}, a; p_{\text{eff}})$.
3. **Hybrid Variational Optimization:** Optimizes continuous parameters $(\vec{\theta}, \beta, b)$ via mini-batch Adam and parameter-shift analytic quantum gradients.

---

### 2. Formal Pseudocode

```text
========================================================================================================
ALGORITHM 1: NA-ADR-HQNN Architecture Controller and Training Pipeline
========================================================================================================
Input:
  - Training dataset: D_train = {(x_i, y_i)}_{i=1}^{N_train}, x_i in [0, pi]^d, y_i in {0, 1}
  - Validation dataset: D_val = {(x_j, y_j)}_{j=1}^{N_val}
  - Estimated physical noise rate: p_eff in [0, 1]
  - Search space: A = {(L, topology, alpha)} with L in {1, 2, 4}, topology in {"none", "linear"}
  - Resource budget: B_hard = (D_max, G_max, P_max)
  - Penalty weights: (lambda_g, lambda_d, lambda_r)
  - Optimization hyperparameters: Epochs E, Batch size B, Learning rate eta

Output:
  - Selected optimal architecture: a* = (L*, topology*, alpha*)
  - Optimized continuous parameters: theta*
  - Final validation performance metrics: {Accuracy, F1, Balanced_Acc, Resource_Overhead}

--------------------------------------------------------------------------------------------------------
STAGE 1: Candidate Feasibility Filtering
--------------------------------------------------------------------------------------------------------
1: Initialize A_feasible <- []
2: For each candidate a = (L, topology, alpha) in A do:
3:     D_a <- ComputeCircuitDepth(a)
4:     G_a <- ComputeTwoQubitGateCount(a)
5:     P_a <- ComputeParameterCount(a)
6:     If (D_a <= D_max) AND (G_a <= G_max) AND (P_a <= P_max) then:
7:         Append a to A_feasible
8:     End If
9: End For
10: If A_feasible is empty then:
11:     Raise InfeasibleResourceBudgetException("No candidate architecture satisfies constraints")
12: End If

--------------------------------------------------------------------------------------------------------
STAGE 2: Noise-Aware Architecture Evaluation & Selection
--------------------------------------------------------------------------------------------------------
13: Initialize BestScore <- +Infinity
14: Initialize BestArchitecture <- None
15: Initialize CandidateScores <- {}

16: For each candidate a in A_feasible do:
17:     // Build PennyLane QNode under mixed-state simulator with noise rate p_eff
18:     QNode_a <- BuildAdaptiveQNode(qubits=d, depth=L, topology=topology, alpha=alpha, noise=p_eff)
19:     
20:     // Train candidate model on D_train for calibration epochs E_cal (E_cal <= E)
21:     theta_a <- TrainCandidateQNN(QNode_a, D_train, epochs=E_cal, batch_size=B, lr=eta)
22:     
23:     // Evaluate validation classification loss
24:     L_cls <- EvaluateCrossEntropyLoss(QNode_a, theta_a, D_val)
25:     
26:     // Evaluate noise robustness loss against ideal baseline
27:     L_ideal <- EvaluateCrossEntropyLoss(QNode_a_ideal, theta_a, D_val)
28:     L_robust <- abs(L_cls - L_ideal) / (L_ideal + 1e-6)
29:     
30:     // Compute normalized resource metrics
31:     G_norm <- ComputeTwoQubitGateCount(a) / G_max
32:     D_norm <- ComputeCircuitDepth(a) / D_max
33:     
34:     // Multi-Objective Scalarization
35:     J_a <- L_cls + (lambda_g * G_norm) + (lambda_d * D_norm) + (lambda_r * L_robust)
36:     CandidateScores[a] <- J_a
37:     
38:     // Deterministic Lexicographic Tie-Breaking
39:     If J_a < BestScore then:
40:         BestScore <- J_a
41:         BestArchitecture <- a
42:     Else If J_a == BestScore then:
43:         If G_a < ComputeTwoQubitGateCount(BestArchitecture) then:
44:             BestArchitecture <- a
45:         Else If D_a < ComputeCircuitDepth(BestArchitecture) then:
46:             BestArchitecture <- a
47:         End If
48:     End If
49: End For

50: a* <- BestArchitecture

--------------------------------------------------------------------------------------------------------
STAGE 3: Full Model Training & Convergence Verification
--------------------------------------------------------------------------------------------------------
51: QNode_optimal <- BuildAdaptiveQNode(qubits=d, depth=L*, topology=topology*, alpha=alpha*, noise=p_eff)
52: theta* <- TrainQNN(QNode_optimal, D_train, D_val, epochs=E, batch_size=B, lr=eta)
53: ValidationMetrics <- EvaluateMetrics(QNode_optimal, theta*, D_val)
54: Return a*, theta*, ValidationMetrics
========================================================================================================
```

---

### 3. Computational Complexity Analysis

#### A. Classical Simulation Complexity
- **State Representation:** Simulation on `default.mixed` requires density operator matrices of dimension $2^n \times 2^n$. The matrix multiplication cost per gate application is $\mathcal{O}(2^{3n})$.
- **Parameter-Shift Differentiation:** Evaluating gradients for $P$ variational parameters requires $2P$ circuit forward passes. For $L$ layers with $n$ qubits, $P = 3nL$.
- **Per-Epoch Simulation Cost:**
  $$T_{\text{epoch}} = \mathcal{O}\left( \frac{N_{\text{train}}}{B} \cdot 2 \cdot (3nL) \cdot 2^{3n} \right)$$
  For our pilot registers ($n=4, L \le 4$), $2^{3n} = 2^{12} = 4096$, easily fitting within standard CPU RAM and sub-second execution times.

#### B. Physical QPU Execution Complexity
- On physical quantum processors, state evolution occurs natively in $\mathcal{O}(D)$ physical execution time, where $D$ is circuit depth.
- Sampling expectation values with statistical precision $\epsilon_{\text{shot}}$ requires $M = \mathcal{O}(1 / \epsilon_{\text{shot}}^2)$ measurement shots.
- **QPU Time per Iteration:**
  $$T_{\text{QPU}} = \mathcal{O}\left( N_{\text{train}} \cdot P \cdot M \cdot \tau_{\text{circuit}} \right)$$
  where $\tau_{\text{circuit}} \approx 100\,\mu\text{s}$ on superconducting transmons. By adaptively pruning depth $L$ from 4 to 1 and removing CNOT gates under noise, **NA-ADR-HQNN reduces QPU execution time by over 75%**.

---

### 4. Controller Flowchart Architecture

```mermaid
flowchart TD
    A["Raw Classical Data (D_train, D_val)"] --> B["Deterministic MinMax Preprocessing [0, pi]"]
    B --> C["QPU Noise Calibration (Read p_eff)"]
    C --> D["Hard Constraints Filter (D_max, G_max, P_max)"]
    D --> E{"Are Feasible Candidates Found?"}
    E -- No --> F["Raise InfeasibleResourceBudgetException"]
    E -- Yes --> G["Evaluate Feasible Set A_feasible"]
    G --> H["Train Candidate QNodes under p_eff"]
    H --> I["Compute Multi-Objective Score J(theta, a)"]
    I --> J["Lexicographic Tie-Breaking Selection a*"]
    J --> K["Full Training of Selected Architecture a*"]
    K --> L["Final Validation Classification & Resource Reporting"]
```
