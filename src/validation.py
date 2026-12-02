"""Sample-level, leakage-safe evaluation helpers."""
from __future__ import annotations

import numpy as np


def assert_group_disjoint(train_ids, valid_ids) -> None:
    overlap = set(train_ids) & set(valid_ids)
    if overlap:
        raise AssertionError(f"sample_id leakage detected: {sorted(overlap)}")


def leave_one_sample_out(sample_ids):
    """Yield integer train/validation indices; all photos of a sample stay together.

    Unlike image-level leave-one-out, samples may have any number of images.
    """
    ids = np.asarray(list(sample_ids), dtype=str)
    unique = list(dict.fromkeys(ids.tolist()))
    if len(unique) < 2:
        raise ValueError("LOSO CV requires at least two distinct samples")
    if np.any(ids == ""):
        raise ValueError("Empty sample_id")
    for held_out in unique:
        valid = np.flatnonzero(ids == held_out)
        train = np.flatnonzero(ids != held_out)
        assert_group_disjoint(ids[train], ids[valid])
        yield train, valid


def validate_curves(y: np.ndarray, *, require_last_100: bool = True) -> None:
    """Reject invalid GSD curves instead of silently repairing ground-truth labels."""
    a = np.asarray(y, dtype=float)
    if a.ndim != 2 or a.shape[1] != 11:
        raise ValueError(f"Expected (n, 11) grain-size curves, got {a.shape}")
    if a.shape[0] == 0 or not np.isfinite(a).all():
        raise ValueError("Empty or non-finite grain-size curves")
    if np.any(a < -1e-8) or np.any(a > 100 + 1e-8):
        raise ValueError("Grain-size percentages must be in [0, 100]")
    if np.any(np.diff(a, axis=1) < -1e-7):
        raise ValueError("Cumulative grain-size curves must be nondecreasing")
    if require_last_100 and not np.allclose(a[:, -1], 100.0, atol=1e-6, rtol=0):
        raise ValueError("200 mm grain-size values must equal 100")
