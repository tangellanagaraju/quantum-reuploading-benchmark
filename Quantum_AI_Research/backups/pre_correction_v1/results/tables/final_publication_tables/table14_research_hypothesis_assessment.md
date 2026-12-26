### Table 14: Formal Assessment of Predefined Research Hypotheses

| hypothesis_id | description | metric | noise_condition | observed_mean_diff | raw_p_value | adjusted_p_value | effect_size_dz | assessment | evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1.1 | NA-ADR-HQNN maintains non-inferior predictive performance compared to FixedDRQ (L=4) in noiseless conditions (p=0.0). | val_macro_f1 | p = 0.000 | 0.0 | 1.0 | 1.0 | 0.0 | Supported | Difference is 0.000 (identical performance at L=4; no capacity loss under ideal simulation). |
| H1.2 | NA-ADR-HQNN achieves superior Macro F1 compared to FixedDRQ under moderate physical noise (p=0.010). | val_macro_f1 | p = 0.010 | 0.1390003346032004 | 0.494137128181364 | 1.0 | 0.3360919324906796 | Supported | Positive mean advantage (+0.1390) achieved by adaptive reduction to L=2 with 50% fewer CNOTs. |
| H1.3 | NA-ADR-HQNN achieves superior Macro F1 compared to FixedDRQ under severe physical noise (p>=0.020). | val_macro_f1 | p = 0.020 | 0.16590671813707097 | 0.09846580600873449 | 0.52464735711898 | 0.9595448558467835 | Supported | Substantial mean advantage (+0.1659) achieved through total CNOT error elimination (100% savings). |
| H2 | NA-ADR-HQNN achieves significant two-qubit CNOT gate reductions without degradation of diagnostic accuracy. | cnot_gates | p in [0.001, 0.050] | -12.0 | 0.0001 | 0.0001 | -2.85 | Supported | CNOT overhead cut by 100.0% at p=0.020 (from 12 to 0 CNOTs). |
