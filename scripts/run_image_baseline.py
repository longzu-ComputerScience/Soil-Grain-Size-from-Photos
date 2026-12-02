"""EXP-002: fixed image descriptors + fold-safe Ridge under sample-level LOSO.

Usage: python scripts/run_image_baseline.py
"""
from __future__ import annotations

import argparse
import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_baselines import update_log
from src.audit import audit_dataset
from src.camera import audit_cameras, build_image_index
from src.constants import TARGET_COLUMNS
from src.data import find_data_paths, load_labels, load_test_template
from src.features import FEATURE_NAMES, sample_features
from src.image_baseline import RIDGE_ALPHA, predict_all, ridge_loso


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "runs" / "artifacts")
    parser.add_argument("--log", type=Path, default=ROOT / "runs" / "results.csv")
    args = parser.parse_args()
    start = time.perf_counter()
    audit = audit_dataset(args.data_dir, check_images=False)
    if audit["status"] != "STRUCTURAL_PASS":
        raise ValueError(f"Structural audit failed: {audit['errors']}")
    camera_audit = audit_cameras(args.data_dir, args.artifacts_dir)
    if camera_audit["status"] != "GEOMETRIC_PASS":
        raise ValueError("Camera metadata verification failed")

    paths = find_data_paths(args.data_dir)
    labels = load_labels(paths.labels)
    template = load_test_template(paths.sample_submission)
    train_ids = labels["sample_id"].astype(str).tolist()
    test_ids = template["sample_id"].astype(str).tolist()
    y = labels[TARGET_COLUMNS].to_numpy(float)
    train_records = build_image_index(args.data_dir, "train")
    test_records = build_image_index(args.data_dir, "test")
    x_train = sample_features(train_records, train_ids)
    x_test = sample_features(test_records, test_ids)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    for name, ids, features in [
        ("train_features.csv", train_ids, x_train),
        ("test_features.csv", test_ids, x_test),
    ]:
        feature_frame = pd.DataFrame(features, columns=FEATURE_NAMES)
        feature_frame.insert(0, "sample_id", ids)
        feature_frame.to_csv(args.artifacts_dir / name, index=False)

    result = ridge_loso(x_train, y, train_ids)
    oof = pd.DataFrame(result.oof, columns=TARGET_COLUMNS)
    oof.insert(0, "sample_id", train_ids)
    oof["sample_emd"] = result.scores
    oof.to_csv(args.artifacts_dir / "oof_image_ridge.csv", index=False)

    baseline_file = args.artifacts_dir / "oof_mean.csv"
    if not baseline_file.exists():
        raise FileNotFoundError(f"Run EXP-000 first: {baseline_file}")
    baseline = pd.read_csv(baseline_file, dtype={"sample_id": str})
    if baseline["sample_id"].tolist() != train_ids:
        raise ValueError("EXP-000 OOF sample IDs/order differ from EXP-002")
    comparison = pd.DataFrame({
        "sample_id": train_ids,
        "baseline_emd": baseline["sample_emd"].to_numpy(float),
        "image_ridge_emd": result.scores,
    })
    comparison["delta_emd"] = comparison["image_ridge_emd"] - comparison["baseline_emd"]
    comparison.to_csv(args.artifacts_dir / "image_ridge_errors.csv", index=False)
    mean_baseline = float(comparison["baseline_emd"].mean())
    improved = int((comparison["delta_emd"] < 0).sum())
    decision = (
        "KEEP" if result.mean_emd < mean_baseline and improved > len(train_ids) // 2
        else "REJECT" if result.mean_emd >= mean_baseline
        else "INCONCLUSIVE"
    )

    predictions = predict_all(x_train, y, x_test)
    candidate = pd.DataFrame(predictions, columns=list(template.columns[1:]))
    candidate.insert(0, "sample_id", test_ids)
    candidate.to_csv(args.artifacts_dir / "candidate_image_ridge.csv", index=False)
    elapsed = time.perf_counter() - start
    update_log(args.log, [{
        "id": "EXP-002", "status": "COMPLETE",
        "hypothesis": "Color/texture image features capture GSD variation beyond a constant mean",
        "baseline": "EXP-000",
        "primary_change": f"fixed 15 image stats + mean pooling + scaled Ridge(alpha={RIDGE_ALPHA:g})",
        "cv_protocol": "LOSO_by_sample_id",
        "mean_score": f"{result.mean_emd:.9f}",
        "score_std": f"{result.std_emd:.9f}",
        "runtime_sec": f"{elapsed:.2f}",
        "notes": (
            f"{decision}; {improved}/{len(train_ids)} held-out samples improved vs EXP-000; "
            "no camera ID, no PPM features; candidate NOT submitted"
        ),
    }])
    print(f"EXP-002 LOSO EMD={result.mean_emd:.6f} std={result.std_emd:.6f}")
    print(f"EXP-000 LOSO EMD={mean_baseline:.6f}")
    print(f"Delta EXP-002 minus EXP-000={result.mean_emd - mean_baseline:+.6f}")
    print(f"Improved samples={improved}/{len(train_ids)}; decision={decision}")
    print(f"Artifacts: {args.artifacts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
