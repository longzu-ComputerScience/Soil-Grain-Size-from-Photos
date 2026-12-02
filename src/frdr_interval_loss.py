"""Label-support-aware PSD loss for external FRDR soil measurements.

An interval [low, high] can be derived from the actual measured sieve
cutoffs and the monotonicity of cumulative PSD. This lower-bound loss
never hallucinates the true passing percentage inside an unmeasured gap.

This is an optional training objective for future research; it has
NOT been used to fit any model or make a Kaggle submission.
"""
from __future__ import annotations

import numpy as np

from src.metrics import LOG_INTERVAL_WEIGHTS
from src.validation import validate_curves


def interval_emd_lower_bound(
    predictions: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Per-sample weighted error necessarily incurred outside label bounds."""
    p = np.asarray(predictions, dtype=float)
    l = np.asarray(lower, dtype=float)
    u = np.asarray(upper, dtype=float)
    validate_curves(p)
    if l.shape != p.shape or u.shape != p.shape:
        raise ValueError("Prediction and CDF interval shape mismatch")
    if not np.isfinite(l).all() or not np.isfinite(u).all():
        raise ValueError("Nonfinite CDF label support")
    if np.any(l < -1e-9) or np.any(u > 100+1e-9) or np.any(l > u+1e-9):
        raise ValueError("Invalid lower/upper CDF bounds")
    if np.any(np.diff(l,axis=1)<-1e-6) or np.any(np.diff(u,axis=1)<-1e-6):
        raise ValueError("Monotonic cumulative label bounds required")
    violations = np.maximum(l-p,0.) + np.maximum(p-u,0.)
    return (violations[:,:-1] * LOG_INTERVAL_WEIGHTS[None,:]).sum(axis=1)
