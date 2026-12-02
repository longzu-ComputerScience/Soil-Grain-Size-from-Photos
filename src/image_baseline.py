"""Leakage-safe sample-level Ridge model for cumulative soil GSD."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.metrics import competition_metric, sample_emd
from src.postprocess import enforce_gsd_constraints
from src.validation import leave_one_sample_out, validate_curves

RIDGE_ALPHA = 10.0


@dataclass(frozen=True)
class ImageCVResult:
    oof: np.ndarray
    scores: np.ndarray
    mean_emd: float
    std_emd: float


def _model():
    # Scaler is refit on each training fold; it never observes held-out data.
    return make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))


def ridge_loso(features: np.ndarray, y: np.ndarray, ids: list[str]) -> ImageCVResult:
    x = np.asarray(features, dtype=float)
    validate_curves(y)
    if x.ndim != 2 or len(x) != len(y) or len(ids) != len(y):
        raise ValueError("Expected one feature row and one target curve per sample")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample_id is forbidden at the sample level")
    if not np.isfinite(x).all():
        raise ValueError("Features must be finite")
    oof = np.full_like(y, np.nan, dtype=float)
    for train_idx, valid_idx in leave_one_sample_out(ids):
        estimator = _model()
        estimator.fit(x[train_idx], y[train_idx])
        oof[valid_idx] = enforce_gsd_constraints(estimator.predict(x[valid_idx]))
    validate_curves(oof)
    scores = sample_emd(y, oof)
    return ImageCVResult(oof, scores, competition_metric(y, oof), float(scores.std(ddof=0)))


def predict_all(features: np.ndarray, y: np.ndarray, test_features: np.ndarray) -> np.ndarray:
    validate_curves(y)
    model = _model()
    model.fit(features, y)
    predictions = enforce_gsd_constraints(model.predict(test_features))
    validate_curves(predictions)
    return predictions
