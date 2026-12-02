"""Camera / image-resolution audit; no target values are used as features."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json
import re

import pandas as pd
from PIL import Image

from src.audit import _matches
from src.data import find_data_paths, image_files, load_labels, load_test_template


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).casefold())


@dataclass(frozen=True)
class ImageRecord:
    split: str
    sample_id: str
    path: Path
    camera: str
    width: int
    height: int
    resolution_scale: float
    effective_ppm: float
    aspect_error: float


def build_image_index(data_dir: str | Path, split: str) -> list[ImageRecord]:
    """Match every image to a sample and PPM camera, checking resize geometry.

    Effective PPM assumes image resizing preserved its physical field of view.
    It is not independent proof that the camera calibration is correct.
    """
    if split not in ("train", "test"):
        raise ValueError(f"Invalid split: {split}")
    paths = find_data_paths(data_dir)
    samples = (
        load_labels(paths.labels)["sample_id"].astype(str).tolist()
        if split == "train"
        else load_test_template(paths.sample_submission)["sample_id"].astype(str).tolist()
    )
    ppm = pd.read_csv(paths.ppm)
    required = {"phone", "width", "height", "ppm"}
    if not required.issubset(ppm.columns):
        raise ValueError(f"Missing camera metadata columns: {required - set(ppm.columns)}")
    camera_rows = ppm.to_dict("records")
    names = [_key(row["phone"]) for row in camera_rows]
    if not all(names) or len(names) != len(set(names)):
        raise ValueError("Missing/duplicate camera identifiers in PPM table")
    records: list[ImageRecord] = []
    image_dir = paths.train_images if split == "train" else paths.test_images
    for file in image_files(image_dir):
        matched = _matches(file.stem, samples)
        if len(matched) != 1:
            raise ValueError(f"Ambiguous sample mapping: {file.name} => {matched}")
        prefix = _key(file.stem)
        cameras = [row for row in camera_rows if prefix.startswith(_key(row["phone"]))]
        if len(cameras) > 1:
            longest = max(len(_key(row["phone"])) for row in cameras)
            cameras = [row for row in cameras if len(_key(row["phone"])) == longest]
        if len(cameras) != 1:
            raise ValueError(f"Missing/ambiguous camera mapping for {file.name}: {cameras}")
        row = cameras[0]
        ref_w, ref_h, ppm_value = int(row["width"]), int(row["height"]), float(row["ppm"])
        if min(ref_w, ref_h, ppm_value) <= 0:
            raise ValueError(f"Invalid camera metadata: {row}")
        with Image.open(file) as image:
            width, height = image.size
        ref_long, ref_short = sorted((ref_w, ref_h), reverse=True)
        long, short = sorted((width, height), reverse=True)
        scale_long, scale_short = long / ref_long, short / ref_short
        aspect_error = abs(scale_long - scale_short) / max(scale_long, scale_short)
        if aspect_error > 0.01:
            raise ValueError(
                f"Aspect ratio does not support simple resize-corrected PPM: {file.name} "
                f"(observed {width}x{height}, reference {ref_w}x{ref_h})"
            )
        scale = (scale_long + scale_short) / 2
        records.append(ImageRecord(
            split, matched[0], file, str(row["phone"]), width, height,
            scale, ppm_value * scale, aspect_error,
        ))
    found = {record.sample_id for record in records}
    if found != set(samples):
        raise ValueError(f"Missing images for samples: {sorted(set(samples) - found)}")
    return records


def audit_cameras(data_dir: str | Path, output_dir: str | Path) -> dict:
    training = build_image_index(data_dir, "train")
    testing = build_image_index(data_dir, "test")
    all_records = training + testing
    details = []
    for (split, camera, width, height), count in sorted(Counter(
        (r.split, r.camera, r.width, r.height) for r in all_records
    ).items()):
        first = next(r for r in all_records if (
            r.split, r.camera, r.width, r.height
        ) == (split, camera, width, height))
        details.append({
            "split": split, "camera": camera, "dimensions": [width, height],
            "images": count, "resolution_scale": round(first.resolution_scale, 6),
            "effective_ppm": round(first.effective_ppm, 6),
            "aspect_error": round(first.aspect_error, 6),
        })
    result = {
        "status": "GEOMETRIC_PASS",
        "train_images": len(training), "test_images": len(testing),
        "train_cameras": dict(Counter(r.camera for r in training)),
        "test_cameras": dict(Counter(r.camera for r in testing)),
        "resolutions": details,
        "max_aspect_error": max(r.aspect_error for r in all_records),
        "limitations": [
            "Effective PPM uses resize scale and assumes unchanged field of view.",
            "Geometric compatibility alone does not independently verify physical calibration.",
            "Unseen iPhone cameras occur only in test images, creating domain shift.",
        ],
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "camera_audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Camera and PPM Audit", "",
        f"Status: **{result['status']}**", "",
        "| Split | Camera | Image resolution | Count | Scale | Adjusted PPM |",
        "|---|---|---|---:|---:|---:|",
    ]
    for entry in details:
        lines.append(
            f"| {entry['split']} | {entry['camera']} | "
            f"{entry['dimensions'][0]}×{entry['dimensions'][1]} | {entry['images']} | "
            f"{entry['resolution_scale']:.4f} | {entry['effective_ppm']:.4f} |"
        )
    lines.extend(["", "## Limits", ""])
    lines.extend(f"- {v}" for v in result["limitations"])
    (output / "camera_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
