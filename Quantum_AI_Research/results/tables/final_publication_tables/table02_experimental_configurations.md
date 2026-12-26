### Table 2: Experimental Hyperparameters and Benchmarking Protocol

| Configuration Parameter | Specification |
| --- | --- |
| Split Protocol | Stratified 60% Train / 20% Validation / 20% Sealed Test |
| Random Seeds | 5 Seeds: [42, 123, 2024, 2025, 2026] |
| Simulated Noise Backend | PennyLane default.mixed (Density Matrix Simulator) |
| Noise Channels | Depolarizing, Amplitude Damping (T1), Phase Damping (T2), Transmon |
| Depolarizing Noise Rates | p in [0.000, 0.001, 0.005, 0.010, 0.020, 0.050] |
| Classical Optimization | Adam Optimizer, lr=0.08, 5 Epochs with validation checkpointing |
| Resource Penalty Weights | lambda_g=0.15 (CNOT), lambda_d=0.10 (Depth), lambda_r=0.20 (Robustness) |
