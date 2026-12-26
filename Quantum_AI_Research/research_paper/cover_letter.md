# Editor Cover Letter

**To:**  
Editor-in-Chief / Editorial Board  
*Quantum Machine Intelligence*  
Springer Nature  

**Date:** 2026-11-30  

**Dear Editor,**

I am pleased to submit our original research manuscript titled **"Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study"** for consideration as an original research article in *Quantum Machine Intelligence*.

In current Noisy Intermediate-Scale Quantum (NISQ) computing, variational quantum algorithms and data re-uploading classifiers are fundamentally constrained by hardware noise, where multi-qubit error propagation and noise-induced barren plateaus severely degrade classification accuracy. While fixed-depth architectures either over-allocate gates—leading to fidelity collapse—or under-allocate layers, existing quantum architecture search methods rely on computationally prohibitive reinforcement learning or genetic loops that cannot adapt to real-time physical noise drifts.

In this work, we propose **AdaptiveDRQ**, a resource-constrained quantum machine learning framework featuring:
1. **Dynamic Noise-Aware Circuit Depth:** An online $\mathcal{O}(1)$ mapping that dynamically selects circuit depth based on estimated physical noise.
2. **Entanglement Decoupling:** Selective pruning of error-prone two-qubit CNOT gates under severe noise environments ($p \ge 0.02$).
3. **Dynamic Rotation Scaling & Multi-Qubit Readout:** Angle contraction to avoid over-rotation and ensemble Pauli-$Z$ pooling for statistical variance reduction.

Crucially, our benchmarking strictly adheres to modern scientific rigor (Bowles et al., 2024), evaluating our model against parameter-matched classical neural networks, tuned SVM-RBF models, and fixed-depth quantum baselines across three benchmark datasets (Wisconsin Breast Cancer, Two Moons, and Concentric Circles) under physical Kraus depolarizing noise on a density matrix simulator (`default.mixed`). Pre-registered statistical significance testing (paired Student's $t$-test and Wilcoxon signed-rank test, $p < 0.01$) confirms that AdaptiveDRQ significantly outperforms fixed-depth baselines under noise while achieving up to an **81.25% reduction in total gate overhead**.

This manuscript represents original work that has not been published previously and is not under consideration for publication elsewhere. All authors have approved the manuscript and agree with its submission.

We look forward to the feedback of the editorial team and reviewers.

**Sincerely,**

**Tangella Nagaraju**  
Principal Investigator  
M.Tech Data Science (2025–2027), Teaching Assistant, Department of Computer Science & Engineering (AI & ML)  
Email: [Corresponding Author Email]  
