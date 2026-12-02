"""Audit actual Kaggle soil competition assets; never guess image mappings."""
from __future__ import annotations
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import pandas as pd
from PIL import Image, UnidentifiedImageError
from src.data import find_data_paths, image_files, load_labels, load_test_template

def _canonical_sample_name(text: str) -> str:
    """Normalize filename variants without weakening sample-ID boundaries."""
    german = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})
    normalized = text.casefold().translate(german)
    return re.sub(r"[,\s_]+", "_", normalized)


def _matches(filename: str, sample_ids: list[str]) -> list[str]:
    filename = _canonical_sample_name(filename)
    matches = []
    for sample in sample_ids:
        pattern = re.escape(_canonical_sample_name(sample))
        if re.search(r'(?<![a-z0-9])' + pattern + r'(?![a-z0-9])', filename):
            matches.append(sample)
    return matches

def _inspect_images(folder: Path, sample_ids: list[str], *, check_headers: bool) -> dict[str, Any]:
    paths = image_files(folder)
    counts: Counter[str] = Counter()
    cameras: Counter[str] = Counter()
    dimensions: Counter[str] = Counter()
    problems: list[str] = []
    for path in paths:
        matched = _matches(path.stem, sample_ids)
        if len(matched) != 1:
            problems.append(f"{path.name}: expected one sample ID, matched {matched}")
        else:
            counts[matched[0]] += 1
        name = path.stem.lower()
        camera = next((s for s in ("iphone", "samsung", "motorola") if s in name), "unknown")
        cameras[camera] += 1
        if check_headers:
            try:
                with Image.open(path) as im:
                    dimensions[f"{im.width}x{im.height} ({im.format})"] += 1
                    im.verify()
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                problems.append(f"{path.name}: invalid image ({type(exc).__name__}: {exc})")
    for sample in sorted(set(sample_ids) - set(counts)):
        problems.append(f"No mapped images for sample_id={sample}")
    return {
        "image_count": len(paths),
        "mapped_image_count": sum(counts.values()),
        "images_per_sample": dict(sorted(counts.items())),
        "cameras_in_filenames": dict(cameras),
        "image_shapes": dict(dimensions),
        "problems": problems,
    }

def audit_dataset(data_dir: str | Path, *, check_images: bool = True) -> dict[str, Any]:
    result: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(Path(data_dir).resolve()),
        "status": "BLOCKED",
        "errors": [], "warnings": [],
    }
    try:
        paths = find_data_paths(data_dir)
        labels = load_labels(paths.labels)
        template = load_test_template(paths.sample_submission)
        ppm = pd.read_csv(paths.ppm)
        if len(ppm) == 0:
            raise ValueError("Empty PPM/camera metadata file")
        if ppm.duplicated().any():
            result["warnings"].append("Identical duplicate rows present in PPM metadata")
        train_ids = labels["sample_id"].astype(str).tolist()
        test_ids = template["sample_id"].astype(str).tolist()
        overlap = set(train_ids) & set(test_ids)
        if overlap:
            result["errors"].append(f"Train/test IDs overlap: {sorted(overlap)}")
        result["train"] = {"sample_count": len(train_ids), "columns": list(labels.columns)}
        result["test"] = {"sample_count": len(test_ids), "sample_ids": test_ids}
        result["ppm"] = {
            "rows": int(len(ppm)), "columns": list(ppm.columns),
            "null_counts": {k: int(v) for k, v in ppm.isnull().sum().to_dict().items()},
        }
        result["training_images"] = _inspect_images(paths.train_images, train_ids, check_headers=check_images)
        result["test_images"] = _inspect_images(paths.test_images, test_ids, check_headers=check_images)
        for key in ("training_images", "test_images"):
            result["errors"].extend(f"{key}: {problem}" for problem in result[key]["problems"])
        result["warnings"].append(
            "Camera-to-PPM join and image-resolution correction are NOT validated by "
            "this structural audit; verify them before using physical-scale image features."
        )
        result["status"] = "FAILED" if result["errors"] else "STRUCTURAL_PASS"
    except (FileNotFoundError, ValueError, KeyError, pd.errors.ParserError) as exc:
        result["errors"].append(str(exc))
        result["status"] = "BLOCKED" if isinstance(exc, FileNotFoundError) else "FAILED"
    return result

def write_audit_report(result: dict[str, Any], artifact_dir: str | Path) -> None:
    output = Path(artifact_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "data_audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Soil Grain Size — Dataset Audit", "",
        f"- **Status:** {result['status']}",
        f"- **Source:** {result['source']}", "",
        "## Errors", "",
        *([f"- {v}" for v in result["errors"]] or ["- None"]), "",
        "## Warnings", "",
        *([f"- {v}" for v in result["warnings"]] or ["- None"]), "",
        "## Structural summary", "", "~~~json",
        json.dumps({k: v for k, v in result.items() if k not in ("errors", "warnings")},
                   indent=2, ensure_ascii=False),
        "~~~", "",
    ]
    (output / "data_audit.md").write_text("\n".join(lines), encoding="utf-8")
