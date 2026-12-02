"""Unlabeled test prediction concentration audit (not a performance estimate)."""
from __future__ import annotations
import numpy as np
from src.validation import validate_curves


def prediction_collapse_audit(predictions: np.ndarray, *, decimals: int = 6) -> dict:
    """Flag repeated entire CDF predictions in an unlabeled test candidate.

    This check detects one type of representation failure, not true Kaggle accuracy.
    Even unique curves can all be wrong because of image/camera domain shift.
    """
    curves = np.asarray(predictions, dtype=float)
    validate_curves(curves)
    if len(curves) < 2:
        raise ValueError("Need at least two distinct test sample rows for audit")
    _, counts = np.unique(np.round(curves, decimals), axis=0, return_counts=True)
    n_unique = len(counts)
    n = len(curves)
    max_group = int(counts.max())
    concentration = float(max_group / n)
    unique_ratio = float(n_unique / n)
    high_collapse = bool(unique_ratio < 0.8 and max_group >= 3)
    return {
        "n_test_samples": n,
        "unique_curves": n_unique,
        "unique_fraction": unique_ratio,
        "largest_identical_curve_group": max_group,
        "largest_identical_curve_fraction": concentration,
        "fraction_predicted_95_or_more_finer_than_2mm": float(np.mean(curves[:, 6] >= 95)),
        "flag": "HIGH_RISK_PREDICTION_COLLAPSE" if high_collapse else "NO_DUPLICATE_COLLAPSE_DETECTED",
        "warning": "Unlabeled predictions only. This is not a score or proof of generalization.",
    }
