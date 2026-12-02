"""Locate the *actual* files published for the competition.

Do not infer a non-existent test.csv from the older prose in the Kaggle dataset
description. Test sample IDs live in sample_submission.csv.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.constants import TARGET_COLUMNS
from src.validation import validate_curves

DATA_FILES = ("Training_labels_updated.csv", "ppm_updated.csv", "sample_submission.csv")
IMAGE_FOLDERS = ("Training-All_Photos_updated", "Test_All_Photos")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class DataPaths:
    labels: Path
    ppm: Path
    sample_submission: Path
    train_images: Path
    test_images: Path


def find_data_paths(data_dir: Path | str) -> DataPaths:
    """Search recursively beneath a user-provided dataset root."""
    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Competition dataset directory not found: {root}")
    matches = {}
    for name in (*DATA_FILES, *IMAGE_FOLDERS):
        options = [item for item in root.rglob(name) if item.is_dir() == (name in IMAGE_FOLDERS)]
        if not options:
            raise FileNotFoundError(f"Missing official Kaggle dataset item: {name} (searched {root})")
        if name in IMAGE_FOLDERS and len(options) > 1:
            # The official archive wraps the photos in name/name. Only discard an
            # empty wrapper when its single subdirectory is the same-named folder.
            wrappers = {
                item for item in options
                if (item / name).is_dir()
                and all(child == item / name for child in item.iterdir())
            }
            options = [item for item in options if item not in wrappers]
        if len(options) > 1:
            raise ValueError(f"Ambiguous dataset: multiple copies of {name}: {options}")
        matches[name] = options[0]
    return DataPaths(
        matches[DATA_FILES[0]],
        matches[DATA_FILES[1]],
        matches[DATA_FILES[2]],
        matches[IMAGE_FOLDERS[0]],
        matches[IMAGE_FOLDERS[1]],
    )


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    replacements = {}
    for col in frame:
        if col == "sample_id":
            continue
        try:
            numeric = float(col)
        except (ValueError, TypeError):
            continue
        for official in TARGET_COLUMNS:
            if np.isclose(float(official), numeric, atol=1e-10, rtol=0):
                replacements[col] = official
                break
    frame = frame.rename(columns=replacements)
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate columns after normalizing diameter labels")
    return frame


def load_labels(path: Path | str) -> pd.DataFrame:
    frame = _normalize_columns(pd.read_csv(path, dtype={"sample_id": str}))
    required = ["sample_id", *TARGET_COLUMNS]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Training labels missing columns: {missing}")
    frame["sample_id"] = frame["sample_id"].astype("string").str.strip()
    if frame.sample_id.isna().any() or (frame.sample_id == "").any():
        raise ValueError("Training labels contain blank sample IDs")
    if frame.sample_id.duplicated().any():
        raise ValueError("Duplicate sample_id in training labels")
    targets = frame[TARGET_COLUMNS].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    validate_curves(targets)
    return frame.assign(**dict(zip(TARGET_COLUMNS, targets.T)))


def load_test_template(path: Path | str) -> pd.DataFrame:
    """Validate target semantics but preserve Kaggle's exact source header spelling."""
    frame = pd.read_csv(path, dtype={"sample_id": str})
    frame.columns = [str(c).strip() for c in frame.columns]
    expected = ["sample_id", *TARGET_COLUMNS]
    if list(_normalize_columns(frame).columns) != expected:
        raise ValueError(f"Unexpected sample submission header: {list(frame.columns)}; expected diameter order {expected}")
    if frame["sample_id"].isna().any() or frame["sample_id"].duplicated().any():
        raise ValueError("Missing or duplicated sample IDs in submission template")
    return frame


def image_files(folder: Path):
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
