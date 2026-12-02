"""Audit FRDR Photogranulometry PSDs without fetching any bulk image archives.

Sources: exact original FRDR DOI 10.20383/103.01316, small metadata files.
The source provides one physical sample per num_publication; image rows
are repeated measurements/frames and are NEVER independent labels.
For nonmatching Kaggle diameter thresholds derive honest cumulative
CDF lower/upper envelopes (no interpolation or invented fine labels).

Public version of the competition-phase ``audit_frdr_photogranulometry.py``.
Only the input/output paths became arguments; parsing and interval logic are unchanged.

Run: python scripts/build_frdr_bounds.py --meta-dir <dir with FRDR metadata> --out-dir runs
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import DIAMETERS_MM

FRDR_DIR = ROOT / "data" / "external" / "frdr"
PSD = FRDR_DIR / "psd_mass_overview_v1_0.xlsx"
FINE_CSV = FRDR_DIR / "psd_mass_path_80_to_0_0018mm.csv"
COARSE_CSV = FRDR_DIR / "psd_mass_path_80_to_0_08mm_no_ballast.csv"
REPORT = ROOT / "runs" / "frdr_source_audit.json"
BOUNDS = ROOT / "runs" / "frdr_cdf_bounds.csv"


def parse_psd_workbook(path: Path) -> pd.DataFrame:
    wb = load_workbook(path, read_only=True, data_only=True)
    frames = []
    for sh in wb:
        values = iter(sh.values)
        header = list(next(values))
        if header[0] != "num_publication":
            raise ValueError(f"Unexpected FRDR spreadsheet schema: {sh.title}")
        frame = pd.DataFrame(list(values), columns=header)
        frame = frame[frame["num_publication"].notna()].copy()
        frame["source_sheet"] = sh.title
        frames.append(frame.dropna(axis=1, how="all"))
    data = pd.concat(frames, ignore_index=True, sort=False)
    ids = data["num_publication"].astype(str).str.zfill(4)
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated physical soil IDs in PSD workbook")
    data.insert(0, "sample_id", ids)
    return data


def measured_cdf_knots(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    knots = []
    for name, value in row.items():
        if not name.startswith("%_") or not name.endswith("mm"):
            continue
        try:
            size = float(name[2:-2])
            percentage = float(value)
        except (ValueError, TypeError):
            continue
        if not np.isfinite(percentage) or not 0 <= percentage <= 100:
            continue
        knots.append((size, percentage))
    knots.sort()
    if not knots:
        raise ValueError("FRDR sample lacks measured sieve/hydrometer cutoffs")
    diam, cdf = (np.array(t, dtype=float) for t in zip(*knots))
    if len(np.unique(diam)) != len(diam):
        raise ValueError("Duplicate physical sieve diameters")
    return diam, cdf


def interval_cdf(knots_mm: np.ndarray, known_cdf: np.ndarray,
                 targets: np.ndarray = DIAMETERS_MM) -> tuple[np.ndarray, np.ndarray]:
    """Tight monotonic CDF bounds supported by published measurements.

    Never linearly interpolate an unknown fraction within an unmeasured
    interval. If sampled CDF itself has nonmonotonic measurement noise,
    fail/flag instead of silently rearranging ground truth.
    """
    diam = np.asarray(knots_mm, dtype=float)
    cdf = np.asarray(known_cdf, dtype=float)
    target = np.asarray(targets, dtype=float)
    if (len(diam) != len(cdf) or len(diam) == 0 or
        not np.all(np.isfinite(diam)) or
        not np.all(np.isfinite(cdf)) or
        np.any(diam <= 0) or np.any(np.diff(diam) <= 0) or
        np.any((cdf < 0) | (cdf > 100))):
        raise ValueError("Invalid measured PSD knots")
    if np.any(np.diff(cdf) < -0.2):
        raise ValueError("Measured PSD is nonmonotone beyond rounding")
    # Clip small monotonicity artifacts (<0.2 p.p.) after collecting audit;
    # not allowed if labels are clearly inconsistent.
    cdf = np.maximum.accumulate(cdf)
    low, high = [], []
    for size in target:
        left = np.flatnonzero(diam <= size + 1e-10)
        right = np.flatnonzero(diam >= size - 1e-10)
        low.append(float(cdf[left[-1]]) if len(left) else 0.0)
        high.append(float(cdf[right[0]]) if len(right) else 100.0)
    return np.asarray(low), np.asarray(high)


def image_metadata_audit(meta: Path) -> dict:
    files = {
        "fine": pd.read_csv(meta / FINE_CSV.name, low_memory=False),
        "coarse": pd.read_csv(meta / COARSE_CSV.name, low_memory=False),
    }
    for k, rows in files.items():
        if not {"sample_id", "image_path", "dry_or_moist"}.issubset(rows.columns):
            raise ValueError(f"Missing image mapping columns: {k}")
        if rows.image_path.isna().any():
            raise ValueError("Missing FRDR photo image path")
        rows["base_filename"] = rows.image_path.map(lambda x: Path(x).name)
        if rows.base_filename.duplicated().any():
            raise ValueError(f"Duplicate source image rows within {k}")
    a = set(files["fine"].base_filename)
    b = set(files["coarse"].base_filename)
    return {
        "fine_csv_rows": len(files["fine"]),
        "fine_soil_ids": files["fine"].sample_id.nunique(),
        "coarse_csv_rows": len(files["coarse"]),
        "coarse_soil_ids": files["coarse"].sample_id.nunique(),
        "overlapping_image_paths": len(a & b),
        "unique_image_paths_in_csv_union": len(a | b),
        "official_full_image_count": 12714,
        "difference_due_to_unlisted_ballast_or_other_images": 12714-len(a | b),
        "note": (
            "Image CSV rows are not independent soil samples; fine/coarse "
            "CSVs overlap for many photos and must be deduplicated by image path."
        ),
    }


def run_audit(meta: Path = FRDR_DIR, bounds: Path = BOUNDS, report: Path = REPORT) -> dict:
    source = parse_psd_workbook(meta / PSD.name)
    images = image_metadata_audit(meta)
    bound_rows = []
    monotone_errors = []
    missing_psd_samples = []
    for _, row in source.iterrows():
        try:
            diam, observed = measured_cdf_knots(row)
        except ValueError as exc:
            if "lacks measured" not in str(exc):
                raise
            missing_psd_samples.append(str(row["sample_id"]))
            continue
        if np.any(np.diff(observed) < -0.2):
            monotone_errors.append(str(row["sample_id"]))
            continue
        low, high = interval_cdf(diam, observed)
        record = {
            "sample_id": row["sample_id"],
            "source_sheet": row["source_sheet"],
            "soil_type": row["type"],
            "measured_sieve_count": len(diam),
            "smallest_measured_mm": float(diam.min()),
        }
        for i, d in enumerate(DIAMETERS_MM):
            key = str(f"{d:g}").replace(".", "_")
            record[f"low_{key}"] = low[i]
            record[f"high_{key}"] = high[i]
        bound_rows.append(record)
    frame = pd.DataFrame(bound_rows)
    bounds.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(bounds, index=False)
    diameters = {}
    for d in DIAMETERS_MM[:-1]:
        key = str(f"{d:g}").replace(".", "_")
        widths = frame[f"high_{key}"] - frame[f"low_{key}"]
        diameters[f"{d:g}mm"] = {
            "n_exact": int(np.count_nonzero(np.isclose(widths, 0))),
            "n_with_max_interval_5pp": int(np.count_nonzero(widths <= 5)),
            "median_interval_width_pp": float(widths.median()),
            "p90_interval_width_pp": float(np.percentile(widths, 90)),
        }
    report_path = report
    report_data = {
        "source": "https://doi.org/10.20383/103.01316",
        "record_id": "bf4bde7e-e966-4ed2-85e1-4638c72c48e0",
        "license": "CC-BY-4.0",
        "physical_soil_sample_count": int(len(source)),
        "unique_soil_type_counts": source["type"].value_counts().to_dict(),
        "workbook_sheets": source["source_sheet"].value_counts().to_dict(),
        "samples_with_valid_monotone_psd": int(len(frame)),
        "nonmonotone_samples_excluded": monotone_errors,
        "missing_psd_samples_excluded": missing_psd_samples,
        "photo_table": images,
        "source_measured_support": diameters,
        "metadata_bytes": {
            name: (meta / name).stat().st_size
            for name in (PSD.name, FINE_CSV.name, COARSE_CSV.name)
        },
        "safety": (
            "FRDR exact measurements/interval CDF bounds only; no invented "
            "labels outside measured sieve cutoffs; no FRDR image data "
            "trained into any competition model; no submission created."
        ),
    }
    report_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    return report_data


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Build FRDR interval CDF bounds at the competition cutoffs.")
    ap.add_argument("--meta-dir", type=Path, default=FRDR_DIR)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    a = ap.parse_args()
    BOUNDS = a.out_dir / "frdr_cdf_bounds.csv"
    REPORT = a.out_dir / "frdr_source_audit.json"
    r = run_audit(a.meta_dir, BOUNDS, REPORT)
    print("SOILS",r["physical_soil_sample_count"],
          "VALID",r["samples_with_valid_monotone_psd"],
          "EXCLUDED_NONMONOTONE",r["nonmonotone_samples_excluded"],
          "EXCLUDED_MISSING",r["missing_psd_samples_excluded"])
    print("PHOTO",r["photo_table"])
    print("LABEL_SUPPORT")
    for k, v in r["source_measured_support"].items():
        print(k,v)
    print("ARTIFACTS",REPORT,BOUNDS)
