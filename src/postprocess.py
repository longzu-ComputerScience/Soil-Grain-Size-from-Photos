from __future__ import annotations
import numpy as np

def enforce_gsd_constraints(pred: np.ndarray) -> np.ndarray:
    x = np.asarray(pred, dtype=float).copy()
    if x.ndim != 2 or x.shape[1] != 11:
        raise ValueError(f"Expected shape (n, 11), got {x.shape}")
    x = np.clip(x, 0.0, 100.0)
    x = np.maximum.accumulate(x, axis=1)
    x[:, -1] = 100.0
    return x
