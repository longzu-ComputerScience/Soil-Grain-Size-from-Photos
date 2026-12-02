"""Evaluation with interval-censored UCL sediment PSD bin labels.

UCL published class mass shares; only two Kaggle thresholds (0.063mm,
2mm) coincide exactly with UCL bin boundaries. Never interpolate or
invent unmeasured fractions for unrelated Kaggle thresholds.

These are independent UCL camera+sediment results, NOT Kaggle EMD.
"""
from __future__ import annotations

import numpy as np

from src.metrics import DIAMETERS_MM, LOG_INTERVAL_WEIGHTS
from src.validation import validate_curves

# Fifteen source PSD bins in micrometers, including the open top category.
BIN_EDGES_UM = np.asarray(
    [0, 4, 8, 16, 31, 63, 125, 250, 500, 1000, 2000,
     4000, 8000, 16000, 32000, np.inf], dtype=float
)
EXACT_THRESHOLD_MM = (0.063, 2.0)


def observed_cdf_bounds(mass_percentages: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return rigorous per-threshold CDF lower/upper bounds from mass bins.

    Assume each source grain-size category represents mass on the interval
    (lower, upper]. Mass may lie anywhere *within* a category; we do not
    pretend to know its finer breakdown. Rounding of the 15 source
    percentages is normalized by their sum (99.98–100.02 observed).
    """
    mass = np.asarray(mass_percentages, dtype=float)
    if mass.ndim != 2 or mass.shape[1] != 15 or len(mass) == 0:
        raise ValueError("Expected nonempty (n,15) UCL mass share rows")
    if not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError("Mass shares must be finite and nonnegative")
    total = mass.sum(axis=1, keepdims=True)
    if np.any(np.abs(total - 100) > 0.1):
        raise ValueError("UCL source bin percentages do not sum to approximately 100")
    mass = mass * (100.0 / total)
    diam_um = DIAMETERS_MM * 1000.0
    lower_mask = BIN_EDGES_UM[1:, None] <= diam_um[None, :]
    upper_mask = BIN_EDGES_UM[:-1, None] < diam_um[None, :]
    low = mass @ lower_mask.astype(float)
    high = mass @ upper_mask.astype(float)
    if np.any(low > high + 1e-8):
        raise ValueError("Invalid PSD threshold bounds")
    # The official last (200mm) has no scoring interval; unlike official
    # task labels, UCL source's >32mm category is not proven finer than 200mm.
    return low, high


def cdf_support_score(
    predictions: np.ndarray, mass_percentages: np.ndarray
) -> dict:
    """Predictive diagnostics on UCL; does not infer full Kaggle EMD."""
    pred = np.asarray(predictions, dtype=float)
    validate_curves(pred)
    low, high = observed_cdf_bounds(mass_percentages)
    if low.shape != pred.shape:
        raise ValueError("Mismatch of UCL sample rows and predictions")
    # Exact UCL measured endpoints: 63um and 2000um (2mm).
    idx63 = int(np.flatnonzero(np.isclose(DIAMETERS_MM, .063))[0])
    idx2 = int(np.flatnonzero(np.isclose(DIAMETERS_MM, 2))[0])
    for idx in (idx63, idx2):
        if not np.allclose(low[:, idx], high[:, idx], atol=1e-9):
            raise ValueError("Expected exact source PSD endpoint")
    abs63 = np.abs(pred[:, idx63] - low[:, idx63])
    abs2 = np.abs(pred[:, idx2] - low[:, idx2])
    # Minimum attainable EMD against any curve inside individual
    # per-threshold UCL bounds: cannot be called actual Kaggle score.
    interval_error = np.maximum(low - pred, 0) + np.maximum(pred - high, 0)
    interval_lower_bound = (
        interval_error[:, :-1] * LOG_INTERVAL_WEIGHTS[None, :]
    ).sum(axis=1)
    return {
        "exact_threshold_0_063mm_mae": float(abs63.mean()),
        "exact_threshold_2mm_mae": float(abs2.mean()),
        "exact_threshold_mean_mae": float(np.mean((abs63 + abs2) / 2)),
        "interval_consistent_log_emd_lower_bound_mean": float(interval_lower_bound.mean()),
        "n_samples": len(pred),
        "per_sample_exact_0_063mm_errors": abs63.tolist(),
        "per_sample_exact_2mm_errors": abs2.tolist(),
        "per_sample_interval_lower_bound": interval_lower_bound.tolist(),
        "source_cdf_0_063mm": low[:, idx63].tolist(),
        "source_cdf_2mm": low[:, idx2].tolist(),
        "pred_cdf_0_063mm": pred[:, idx63].tolist(),
        "pred_cdf_2mm": pred[:, idx2].tolist(),
        "interpretation": (
            "Two exact source PSD boundaries, plus a lower bound on "
            "log-weighted EMD using interval-censored labels. "
            "Neither is Kaggle public/private performance."
        ),
    }
