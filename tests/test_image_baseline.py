"""Regression checks for image descriptors, camera mapping and LOSO."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.camera import ImageRecord, build_image_index
from src.constants import TARGET_COLUMNS
from src.features import FEATURE_NAMES, image_features, sample_features
from src.image_baseline import predict_all, ridge_loso
from src.validation import validate_curves


def test_image_descriptors_and_mean_pooling(tmp_path):
    photos = []
    for i, color in enumerate(((20, 40, 60), (100, 140, 200)), start=1):
        path = tmp_path / f"photo_{i}.png"
        Image.new("RGB", (40, 25), color).save(path)
        photos.append(path)
    first = image_features(photos[0])
    second = image_features(photos[1])
    records = [
        ImageRecord("train", "S", path, "phone", 40, 25, 1.0, 10.0, 0.0)
        for path in photos
    ]
    pooled = sample_features(records, ["S"])
    assert first.shape == second.shape == (len(FEATURE_NAMES),)
    assert np.allclose(pooled[0], (first + second) / 2)
    with pytest.raises(ValueError):
        sample_features(records, ["missing"])


def test_camera_mapping_and_resolution_scaling(tmp_path):
    (tmp_path / "Training-All_Photos_updated").mkdir()
    (tmp_path / "Test_All_Photos").mkdir()
    pd.DataFrame([
        {"phone": "Motorola Edge", "camera": "motorola edge 20",
         "width": 4000, "height": 1800, "ppm": 11.492},
        {"phone": "iPhone 14", "camera": "iPhone 14",
         "width": 4000, "height": 3000, "ppm": 10.0},
    ]).to_csv(tmp_path / "ppm_updated.csv", index=False)
    pd.DataFrame([
        {"sample_id": "A", **{c: (100 if c == "200" else 40) for c in TARGET_COLUMNS}}
    ]).to_csv(tmp_path / "Training_labels_updated.csv", index=False)
    pd.DataFrame([
        {"sample_id": "HPC_Muenster_BS6_9_0-10m",
         **{c: 0 for c in TARGET_COLUMNS}}
    ]).to_csv(tmp_path / "sample_submission.csv", index=False)
    Image.new("RGB", (160, 72)).save(
        tmp_path / "Training-All_Photos_updated" / "Motorola_Edge_A_01.jpg"
    )
    Image.new("RGB", (40, 30)).save(
        tmp_path / "Test_All_Photos" / "iPhone14_HPC_Münster_BS6_9,0-10m (1).JPG"
    )
    train = build_image_index(tmp_path, "train")
    test = build_image_index(tmp_path, "test")
    assert len(train) == len(test) == 1
    assert train[0].camera == "Motorola Edge"
    assert train[0].resolution_scale == pytest.approx(0.04)
    assert train[0].effective_ppm == pytest.approx(11.492 * 0.04)
    assert test[0].sample_id == "HPC_Muenster_BS6_9_0-10m"


def test_ridge_loso_is_deterministic_and_constrained():
    ids = ["S1", "S2", "S3", "S4"]
    x = np.array([[0., 1.], [1., 0.], [2., 1.], [1., 2.]])
    y = np.array([[v] * 10 + [100.] for v in (10., 25., 65., 80.)])
    first = ridge_loso(x, y, ids)
    second = ridge_loso(x, y, ids)
    assert first.oof.shape == (4, 11)
    assert np.allclose(first.oof, second.oof)
    validate_curves(first.oof)
    validate_curves(predict_all(x, y, x[:2]))
    with pytest.raises(ValueError, match="Duplicate"):
        ridge_loso(x, y, ["S1", "S1", "S3", "S4"])
