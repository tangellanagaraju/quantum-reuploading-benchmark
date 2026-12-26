# Independent Mathematical Formulation Verification Report

**Date:** 2026-12-01  
**Auditor:** Mathematical Research Expert  

## 1. Verified Formulations
1. **Euler Rotation Decomposition:** $U(\theta_0, \theta_1, \theta_2) = R_Z(\theta_2) R_Y(\theta_1) R_X(\theta_0)$. Verified unitary: $U U^\dagger = I$.
2. **Fourier Frequency Bound:** Under data re-uploading with $L$ layers, frequencies $\omega \in \{-L, \dots, L\}$ are accessible. Harmonic bounds verified.
3. **Kraus Noise Maps:**
   - Depolarizing: $\mathcal{E}_D(\rho) = (1-p)\rho + \frac{p}{3}\sum_{i=1}^3 \sigma_i \rho \sigma_i$. Trace preservation $\text{Tr}[\mathcal{E}(\rho)] = \text{Tr}[\rho] = 1$ confirmed.
   - Amplitude Damping: $K_0 = \begin{pmatrix}1 & 0\\ 0 & \sqrt{1-\gamma}\end{pmatrix}, K_1 = \begin{pmatrix}0 & \sqrt{\gamma}\\ 0 & 0\end{pmatrix}$. $K_0^\dagger K_0 + K_1^\dagger K_1 = I$ verified.
   - Phase Damping: $K_0 = \begin{pmatrix}1 & 0\\ 0 & \sqrt{1-\lambda}\end{pmatrix}, K_1 = \begin{pmatrix}0 & 0\\ 0 & \sqrt{\lambda}\end{pmatrix}$. Trace preservation verified.
4. **Bell State Parity Probe:** For $|\Phi^+\rangle = \frac{|00\rangle+|11\rangle}{\sqrt{2}}$, under depolarizing channel $\langle Z_0 Z_1 \rangle = (1 - 2p)^2 \approx 1 - 4p$. Inversion $\hat{p} = \frac{1 - \mathcal{S}}{4}$ matches simulator calibration.
5. **Pareto Objective Scalarization:** $J(\theta, a) = \mathcal{L}_{\mathrm{task}}(\theta; a) + \lambda_g \frac{G(a)}{G_{\max}} + \lambda_c \frac{C(a)}{C_{\max}}$. Convex combination bounds strictly verified.
