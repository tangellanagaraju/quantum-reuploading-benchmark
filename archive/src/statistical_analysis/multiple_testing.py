"""
src/statistical_analysis/multiple_testing.py
============================================
Multiple comparison corrections (Holm-Bonferroni, Bonferroni, Benjamini-Hochberg).
"""

from __future__ import annotations

import numpy as np


def adjust_p_values(p_values: list[float] | np.ndarray, method: str = "holm") -> list[float]:
    """
    Adjusts raw p-values to control Family-Wise Error Rate (FWER) or False Discovery Rate (FDR).
    
    Methods:
      - 'bonferroni': p_adj = min(1.0, p * m)
      - 'holm': step-down Holm-Bonferroni
      - 'fdr_bh': Benjamini-Hochberg procedure
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m <= 1:
        return list(p)
        
    method = method.lower()
    
    if method == "bonferroni":
        return [float(min(1.0, val * m)) for val in p]
        
    elif method == "holm":
        order = np.argsort(p)
        sorted_p = p[order]
        adjusted = np.empty(m, dtype=float)
        
        cum_max = 0.0
        for i in range(m):
            rank = i + 1
            adj = (m - rank + 1) * sorted_p[i]
            cum_max = max(cum_max, adj)
            adjusted[i] = min(1.0, cum_max)
            
        # restore original ordering
        inv_order = np.empty(m, dtype=int)
        inv_order[order] = np.arange(m)
        return [float(val) for val in adjusted[inv_order]]
        
    elif method in ["fdr_bh", "benjamini_hochberg"]:
        order = np.argsort(p)
        sorted_p = p[order]
        adjusted = np.empty(m, dtype=float)
        
        cum_min = 1.0
        for i in range(m - 1, -1, -1):
            rank = i + 1
            adj = (m / rank) * sorted_p[i]
            cum_min = min(cum_min, adj)
            adjusted[i] = min(1.0, cum_min)
            
        inv_order = np.empty(m, dtype=int)
        inv_order[order] = np.arange(m)
        return [float(val) for val in adjusted[inv_order]]
        
    else:
        raise ValueError(f"Unknown correction method: {method}. Choose 'bonferroni', 'holm', or 'fdr_bh'.")
