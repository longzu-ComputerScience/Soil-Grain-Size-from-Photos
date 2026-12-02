"""Official competition score: mean logarithmically weighted EMD.

Source: https://www.kaggle.com/competitions/soil-grain-size-from-photos/overview
F and F-hat are cumulative percentages (0..100), not fractions (0..1).
"""
from __future__ import annotations

import numpy as np

from src.constants import TARGET_COLUMNS

DIAMETERS_MM = np.asarray([float(col) for col in TARGET_COLUMNS], dtype=float)
LOG_INTERVAL_WEIGHTS = np.diff(np.log10(DIAMETERS_MM))


def sample_emd(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per-sample EMD as area between two cumulative curves on log10 diameter."""
    truth = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    if truth.ndim == 1:
        truth = truth[None, :]
    if prediction.ndim == 1:
        prediction = prediction[None, :]
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[1] != 11:
        raise ValueError(
            f"Expected matching (n_samples, 11) arrays; got {truth.shape}, {prediction.shape}"
        )
    if not (np.isfinite(truth).all() and np.isfinite(prediction).all()):
        raise ValueError("EMD arrays must contain finite values")
    # The final support point has no interval to its right.
    return (np.abs(truth[:, :-1] - prediction[:, :-1]) * LOG_INTERVAL_WEIGHTS).sum(axis=1)


def competition_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Average of per-sample official EMD values (lower is better)."""
    scores = sample_emd(y_true, y_pred)
    if scores.size == 0:
        raise ValueError("Cannot score an empty batch")
    return float(scores.mean())
