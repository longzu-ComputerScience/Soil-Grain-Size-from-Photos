"""Deterministic, label-free visual features for a tiny-sample baseline."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.camera import ImageRecord


FEATURE_NAMES = [
    "red_mean", "green_mean", "blue_mean",
    "red_std", "green_std", "blue_std",
    "gray_q10", "gray_q50", "gray_q90",
    "gray_entropy_16", "saturation_mean", "saturation_std",
    "gradient_mean", "gradient_q90", "laplacian_abs_mean",
]

# EXP-003: remove color and saturation, leaving seven pre-specified
# grayscale distribution / texture descriptors. No hyperparameter tuning.
GRAY_TEXTURE_FEATURE_NAMES = [
    "gray_q10", "gray_q50", "gray_q90", "gray_entropy_16",
    "gradient_mean", "gradient_q90", "laplacian_abs_mean",
]


def image_features(path: Path) -> np.ndarray:
    """Compute simple color and texture descriptors from a small thumbnail.

    All transformations are fixed; there are no dataset statistics or labels
    used to extract an image's features.
    """
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((160, 160), Image.Resampling.LANCZOS)
        rgb = np.asarray(image, dtype=np.float64) / 255.0
    if min(rgb.shape[:2]) < 4:
        raise ValueError(f"Image too small: {path}")
    channel_means = rgb.mean(axis=(0, 1))
    channel_stds = rgb.std(axis=(0, 1))
    gray = rgb @ np.array([0.299, 0.587, 0.114])
    quantiles = np.quantile(gray, [0.1, 0.5, 0.9])
    histogram = np.histogram(gray, bins=16, range=(0, 1))[0].astype(float)
    probabilities = histogram / histogram.sum()
    probabilities = probabilities[probabilities > 0]
    entropy = -float(np.sum(probabilities * np.log2(probabilities)))
    saturation = rgb.max(axis=2) - rgb.min(axis=2)
    dx = np.abs(np.diff(gray, axis=1)).ravel()
    dy = np.abs(np.diff(gray, axis=0)).ravel()
    gradients = np.concatenate([dx, dy])
    laplacian = np.abs(
        4 * gray[1:-1, 1:-1] - gray[2:, 1:-1] - gray[:-2, 1:-1]
        - gray[1:-1, 2:] - gray[1:-1, :-2]
    )
    features = np.concatenate([
        channel_means, channel_stds, quantiles,
        [entropy, saturation.mean(), saturation.std(),
         gradients.mean(), np.quantile(gradients, 0.9), laplacian.mean()],
    ])
    if features.shape != (len(FEATURE_NAMES),) or not np.isfinite(features).all():
        raise ValueError(f"Invalid features from image {path}")
    return features


def sample_features(records: list[ImageRecord], sample_ids: list[str]) -> np.ndarray:
    """Mean-pool photos by sample, preserving the requested sample ordering."""
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    for record in records:
        grouped[record.sample_id].append(image_features(record.path))
    if set(grouped) != set(sample_ids) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Sample IDs and image groups do not match exactly")
    result = np.stack([np.mean(grouped[sample], axis=0) for sample in sample_ids])
    if not np.isfinite(result).all():
        raise ValueError("Feature matrix contains NaN/Inf")
    return result
