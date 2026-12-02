"""Non-image baselines for tiny-sample grain-size prediction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.metrics import competition_metric, sample_emd
from src.validation import leave_one_sample_out, validate_curves


@dataclass(frozen=True)
class CVResult:
    method: str
    oof: np.ndarray
    scores: np.ndarray
    mean_emd: float
    std_emd: float


def constant_predictor(y_train: np.ndarray, method: str) -> np.ndarray:
    """Create a valid constant cumulative curve *from training-fold labels only*."""
    validate_curves(y_train)
    if method == "mean":
        prediction = y_train.mean(axis=0)
    elif method == "median":
        prediction = np.median(y_train, axis=0)
    else:
        raise ValueError(f"Unknown baseline: {method}")
    # Average/median of nondecreasing GSD curves are themselves valid.
    validate_curves(prediction[None, :])
    return prediction


def run_constant_loso(y: np.ndarray, sample_ids, method: str) -> CVResult:
    validate_curves(y)
    ids = list(sample_ids)
    if len(ids) != len(y):
        raise ValueError("sample IDs and target rows have different lengths")
    if len(set(ids)) != len(ids):
        raise ValueError("Pass one target curve per sample, not one row per photo")
    oof = np.full_like(y, np.nan, dtype=float)
    for train_idx, val_idx in leave_one_sample_out(ids):
        predicted = constant_predictor(y[train_idx], method)
        oof[val_idx] = predicted
    validate_curves(oof)
    scores = sample_emd(y, oof)
    return CVResult(method, oof, scores, competition_metric(y, oof), float(scores.std(ddof=0)))
