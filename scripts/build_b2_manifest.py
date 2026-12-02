"""Rebuild the EXP-027 B2 input manifest (``meta_v2.json``) from authorized inputs.

The manifest is the payload of the ``extract2`` kernel. It lists:

* every official Kaggle photo (train + test) with its sample ID, camera and
  effective device pixel density (``src.camera.build_image_index``);
* FRDR Photogranulometry photos: for each physical soil with valid interval
  bounds, the first image of up to four *dry* trays and of one *moist* tray
  (B2 trains on the dry bags only; moist bags belong to ablation B1);
* UCL (Gong & Burningham) iPhone 24 mm photos of the 35 **non-sealed**
  samples as ZIP-member ranges, plus their interval CDF labels for
  evaluation only. The 12 sealed hold-out IDs are excluded.

Selection uses identifiers, tray numbers, moisture flags and file names only,
never PSD values. With the same inputs the output equals the competition-phase
manifest (SHA-256 6849bd35...c281c8 for the original JSON bytes).

Inputs (none are redistributed in this repository; see docs/reproduction.md):
  --data-dir         official competition data (Kaggle rules apply)
  --frdr-meta-dir    FRDR metadata CSVs psd_mass_path_80_to_0_0018mm.csv and
                     psd_mass_path_80_to_0_08mm_no_ballast.csv (DOI 10.20383/103.01316)
  --frdr-bounds      output of scripts/build_frdr_bounds.py
  --ucl-zip-manifest central-directory manifest of SamplePhotos_ID_zoomlevel.zip
                     (Zenodo 21805039), produced from HTTP Range requests
  --ucl-bins         per-sample UCL mass-bin percentages (Gong_DebenData.xlsx, sheet sample_%)
  --ucl-sealed-plan  JSON with "selected_sample_ids" (the 12 sealed IDs)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.camera import build_image_index  # noqa: E402
from src.ucl_validation import observed_cdf_bounds  # noqa: E402

FRDR_BASE = "https://www.frdr-dfdr.ca/repo/files/1/published/publication_1311/submitted_data/images_soil/"
FRDR_NAME = re.compile(r"^(\d{4})_(artificial|bulk|splitspoon|ballast)_(dry|moist)_tray(\d{3})_(\d{2})\.jpg$")
UCL_NAME = re.compile(r"^GongD(\d+)_IMG_\d+_24mm\.JPG$")
UCL_FIELDS = ("name", "compressed_bytes", "uncompressed_bytes", "compression_method", "crc32", "local_header_offset")


def frdr_entries(fine_csv: Path, coarse_csv: Path, bounds_csv: Path) -> list[dict]:
    valid = set(pd.read_csv(bounds_csv, dtype={"sample_id": str}).sample_id.str.zfill(4))
    d = pd.concat([pd.read_csv(f, usecols=["sample_id", "image_path", "dry_or_moist"], low_memory=False)
                   for f in (fine_csv, coarse_csv)])
    d["name"] = d.image_path.str.split("/").str[-1]
    d = d.drop_duplicates("name")
    d["sid"] = d.sample_id.astype(int).astype(str).str.zfill(4)
    p = d.name.str.extract(FRDR_NAME)
    d = d.assign(type=p[1], moist=p[2], tray=p[3], idx=p[4])
    d = d[d.type.notna() & d.sid.isin(valid) & (d.type != "ballast")]
    d = d[[n.startswith(s + "_") for n, s in zip(d.name, d.sid)]]
    out = []
    for sid, g in sorted(d.groupby("sid")):
        for state, cap in (("dry", 4), ("moist", 1)):
            h = g[g.moist == state].sort_values(["tray", "idx"])
            for tray in list(dict.fromkeys(h.tray))[:cap]:
                r = h[h.tray == tray].iloc[0]
                out.append({"sample_id": sid, "source_name": r["name"], "url": FRDR_BASE + r["name"],
                            "moisture": state, "tray": tray})
    return out


def ucl_parts(zip_manifest: dict, bins: dict[int, list[float]], sealed: set[int]):
    entries = []
    for e in zip_manifest["all_entries"]:
        m = UCL_NAME.match(e["name"])
        if not m or e["is_dir"]:
            continue
        sid = int(m.group(1))
        if sid in sealed or sid not in bins:
            continue
        entries.append({"sample_id": f"UCL{sid:03d}", **{k: e[k] for k in UCL_FIELDS}})
    dev_ids = sorted({u["sample_id"] for u in entries})
    lo, hi = observed_cdf_bounds(np.array([bins[int(s[3:])] for s in dev_ids], float))
    labels = [{"sample_id": s, "lo": lo[i].tolist(), "hi": hi[i].tolist()} for i, s in enumerate(dev_ids)]
    return entries, labels


def kaggle_images(data_dir: Path) -> list[dict]:
    rows = []
    for split in ("train", "test"):
        for r in build_image_index(data_dir, split):
            rows.append({"split": split, "sample_id": r.sample_id, "name": unicodedata.normalize("NFC", r.path.name),
                         "camera": r.camera, "ppm": float(r.effective_ppm)})
    return rows


def build_manifest(data_dir, fine_csv, coarse_csv, bounds_csv, ucl_zip_manifest, ucl_bins, sealed_plan) -> dict:
    zman = json.loads(Path(ucl_zip_manifest).read_text(encoding="utf-8"))
    sealed = set(json.loads(Path(sealed_plan).read_text(encoding="utf-8"))["selected_sample_ids"])
    bins = {s["sample_id"]: s["percentage"]
            for s in json.loads(Path(ucl_bins).read_text(encoding="utf-8"))["samples"]}
    ucl, ucl_lab = ucl_parts(zman, bins, sealed)
    return {"kaggle_images": kaggle_images(Path(data_dir)),
            "frdr_entries": frdr_entries(Path(fine_csv), Path(coarse_csv), Path(bounds_csv)),
            "ucl_zip_url": zman["source_url"], "ucl_entries": ucl, "ucl_dev_labels": ucl_lab,
            "sealed_ucl_excluded": sorted(sealed)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rebuild the B2 extraction manifest.")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--frdr-meta-dir", type=Path, required=True)
    ap.add_argument("--frdr-bounds", type=Path, required=True)
    ap.add_argument("--ucl-zip-manifest", type=Path, required=True)
    ap.add_argument("--ucl-bins", type=Path, required=True)
    ap.add_argument("--ucl-sealed-plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "meta_v2.json")
    a = ap.parse_args(argv)
    meta = build_manifest(a.data_dir, a.frdr_meta_dir / "psd_mass_path_80_to_0_0018mm.csv",
                          a.frdr_meta_dir / "psd_mass_path_80_to_0_08mm_no_ballast.csv", a.frdr_bounds,
                          a.ucl_zip_manifest, a.ucl_bins, a.ucl_sealed_plan)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(meta), encoding="utf-8")
    dry = sum(e["moisture"] == "dry" for e in meta["frdr_entries"])
    print(f"wrote {a.out}: kaggle {len(meta['kaggle_images'])} photos, FRDR {len(meta['frdr_entries'])} photos "
          f"({dry} dry), UCL-dev {len(meta['ucl_entries'])} photos / {len(meta['ucl_dev_labels'])} soils")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
