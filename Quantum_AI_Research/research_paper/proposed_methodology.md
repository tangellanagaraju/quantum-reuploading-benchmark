# Proposed Methodology: Noise-Aware Adaptive Data Re-Uploading (AdaptiveDRQ)

**Researcher:** Tangella Nagaraju  
**Working Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  

---

## 1. Problem Formulation: The Noise–Expressivity Dilemma

In parameterized quantum machine learning, classical data re-uploading expands model expressivity by synthesizing higher Fourier frequencies proportional to the circuit depth $L$ (Schuld et al., 2021). However, under realistic NISQ conditions characterized by physical noise rates $p > 0$, circuit noise accumulates exponentially with depth, inducing Noise-Induced Barren Plateaus (NIBP) (Wang et al., 2021). 

Existing models (e.g., Pérez-Salinas et al., 2020) employ a fixed, static circuit depth $L$ chosen heuristically a priori. This leads to severe failure modes:
1. **Under-parameterization in Low-Noise Regimes:** Choosing small $L$ under-utilizes hardware coherence, restricting Fourier expressivity.
2. **Noise Catastrophe in High-Noise Regimes:** Choosing large $L$ drives the quantum state into the maximally mixed state, destroying gradient signals and collapsing classification accuracy.

---

## 2. Proposed Architecture: AdaptiveDRQ

To resolve this dilemma, we propose **AdaptiveDRQ**, a hybrid quantum-classical architecture that dynamically configures its circuit topology—specifically the depth $L \in \{1, 2, 4, 6\}$ and the entangling connectivity $E \in \{0, 1\}$—conditioned on a lightweight physical noise calibration probe before parameter training begins.

### 2.1 Discrete Architectural Variables
The quantum circuit structure is governed by two discrete variables:
- $L \in \{1, 2, 4, 6\}$: Total number of data re-uploading and variational rotation layers.
- $E \in \{0, 1\}$: Binary switch controlling multi-qubit CNOT entanglement ($E=1$: circular CNOT ring; $E=0$: decoupled separable qubits).

Because $L$ and $E$ are discrete structural integers, they **cannot be optimized via standard continuous gradient backpropagation** or parameter-shift rules ($\frac{\partial \mathcal{L}}{\partial L}$ is mathematically undefined).

---

## 3. Lightweight Online Noise Probe and Calibration

Rather than relying on computationally prohibitive evolutionary supernet searches (e.g., QuantumNAS, Du et al., 2022) which require thousands of quantum circuit executions, AdaptiveDRQ determines the hardware noise state through an instantaneous 3-gate calibration probe.

### 3.1 The Bell-State Fidelity Probe
We execute an elementary probe circuit preparing a maximally entangled Bell pair $|\Phi^+\rangle = \frac{|00\rangle + |11\rangle}{\sqrt{2}}$ on adjacent qubits:
1. Apply Hadamard gate: $H |0\rangle = \frac{|0\rangle + |1\rangle}{\sqrt{2}}$ on wire 0.
2. Apply CNOT gate: $\text{CNOT}_{0 \to 1} |\Phi^+\rangle$.
3. Measure the parity correlator:
   $$\mathcal{S}_{\text{probe}} = \langle Z_0 Z_1 \rangle$$

In an ideal, noiseless system, $\mathcal{S}_{\text{ideal}} = 1.0$. In the presence of depolarizing and dephasing noise of effective rate $p$, the observed correlator attenuates as:
$$\mathcal{S}_{\text{noisy}} = (1 - \hat{p}_{\text{eff}})^2$$

The estimated effective noise level $\hat{p} \in [0, 1]$ is extracted directly as:
$$\hat{p} = \max\left(0, 1 - \sqrt{\max(0, \mathcal{S}_{\text{probe}})}\right)$$

This calibration requires only a single circuit execution and negligible sampling overhead ($\sim 100$ shots or exact statevector evaluation).

---

## 4. Deterministic Depth and Entanglement Selection Algorithm

Given the calibrated noise estimate $\hat{p}$, the discrete architecture $(L^*, E^*)$ is determined using a closed-form threshold rule derived from empirical coherence boundaries:

### 4.1 Depth Selection Rule:
$$L^*(\hat{p}) = \begin{cases} 
6 & \text{if } \hat{p} < 0.005 \quad (\text{Coherent Regime: Maximum Fourier Expressivity}) \\
4 & \text{if } 0.005 \le \hat{p} < 0.02 \quad (\text{Mild Noise: Balanced Expressivity}) \\
2 & \text{if } 0.02 \le \hat{p} < 0.05 \quad (\text{Moderate Noise: Trainability Preservation}) \\
1 & \text{if } \hat{p} \ge 0.05 \quad (\text{Severe Noise: Minimal Decoherence Exposure})
\end{cases}$$

### 4.2 Entanglement Gating Rule:
Because two-qubit CNOT gates typically exhibit an order of magnitude higher error rates than single-qubit rotations ($\epsilon_{\text{CNOT}} \approx 10 \times \epsilon_{1Q}$ on superconducting QPUs), two-qubit entanglement is disabled in severe noise regimes:
$$E^*(\hat{p}) = \begin{cases} 
1 & \text{if } \hat{p} < 0.05 \quad (\text{Circular CNOT Ring Active}) \\
0 & \text{if } \hat{p} \ge 0.05 \quad (\text{Separable Single-Qubit Rotations Only})
\end{cases}$$

---

## 5. Mathematical Optimization Objective

Once the discrete architecture $\mathcal{A}^* = (L^*, E^*)$ is fixed by the noise probe, continuous variational parameter optimization proceeds over $\boldsymbol{\theta} \in \mathbb{R}^{L^* \times n \times 3}$.

The complete multi-objective optimization problem is formulated as:
$$\min_{\boldsymbol{\theta}} \mathcal{J}(\boldsymbol{\theta}; \mathcal{A}^*) = \mathcal{L}_{\text{task}}(\boldsymbol{\theta}; \mathcal{A}^*) + \lambda_1 \cdot \text{Depth}(L^*) + \lambda_2 \cdot N_{\text{CNOT}}(L^*, E^*)$$

where:
- $\mathcal{L}_{\text{task}}$ is the classification loss (MSE or BCE) evaluated over training data.
- $\text{Depth}(L^*) = L^* \cdot (3 + E^*)$ represents total circuit depth.
- $N_{\text{CNOT}}(L^*, E^*) = L^* \cdot n \cdot E^*$ penalizes noisy two-qubit interactions.
- $\lambda_1, \lambda_2 \ge 0$ are resource regularization hyperparameters.

Continuous parameters $\boldsymbol{\theta}$ are updated using the Adam optimizer with gradients computed via the exact parameter-shift rule:
$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \cdot \text{Adam}\left( \nabla_{\boldsymbol{\theta}} \mathcal{L}_{\text{task}} \right)$$

---

## 6. Algorithmic Pseudocode

```
Algorithm 1: AdaptiveDRQ Training Procedure
--------------------------------------------------------------------------------
Input: Training dataset D_train = {(x_i, y_i)}, Learning rate eta, Epochs T
Output: Optimized parameters theta*, Selected architecture (L*, E*)

1. // Step 1: Physical Noise Calibration
2. Execute Bell-state probe circuit: S_probe = <Z_0 Z_1>
3. Compute noise estimate: p_hat = max(0, 1 - sqrt(max(0, S_probe)))

4. // Step 2: Architecture Selection
5. Determine depth L* via Eq. (Depth Selection Rule)
6. Determine entanglement E* via Eq. (Entanglement Gating Rule)
7. Instantiate quantum circuit with L* layers and entanglement mode E*

8. // Step 3: Variational Parameter Initialization
9. Initialize theta ~ Uniform(-pi, pi) with shape (L*, n, 3)

10. // Step 4: Parameter Optimization Loop
11. for epoch = 1 to T do:
12.     for batch (X_b, y_b) in D_train do:
13.         Compute predictions: y_pred = [Circuit(x, theta) for x in X_b]
14.         Compute loss: Loss = MeanSquaredError(y_pred, y_b)
15.         Compute analytical gradients g = nabla_theta Loss via parameter-shift
16.         Update theta <- Adam(theta, g, eta)
17.     end for
18. end for

19. return theta*, (L*, E*)
```
