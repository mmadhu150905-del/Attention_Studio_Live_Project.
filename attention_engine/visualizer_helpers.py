"""
Visualizer and Heatmap Formatters for Attention Matrices
Module 12: Advanced Attention
Author: Machine Learning B02 Production Series
"""

from typing import List, Dict, Any, Optional
import numpy as np


def matrix_to_heatmap_data(
    weights: List[List[float]],
    row_tokens: List[str],
    col_tokens: List[str]
) -> Dict[str, Any]:
    """
    Formats an attention matrix into a rich interactive heatmap data structure.
    Includes cell coordinates, value, and color intensity.
    """
    n_rows = len(row_tokens)
    n_cols = len(col_tokens)

    cells = []
    for r in range(n_rows):
        for c in range(n_cols):
            val = float(weights[r][c])
            cells.append({
                "row_idx": r,
                "col_idx": c,
                "row_token": row_tokens[r],
                "col_token": col_tokens[c],
                "weight": round(val, 4),
                "percentage": round(val * 100.0, 1),
                "intensity": min(1.0, max(0.0, val))
            })

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "row_tokens": row_tokens,
        "col_tokens": col_tokens,
        "cells": cells
    }
