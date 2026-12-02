"""Offline tests for the kernel builder, manifest builder and FRDR interval bounds."""
from __future__ import annotations

import ast
import base64
import gzip
import json

import numpy as np
import pandas as pd
import pytest

from scripts.build_b2_manifest import frdr_entries, ucl_parts
from scripts.build_frdr_bounds import interval_cdf
from scripts.kaggle_tilemil.build_kernels import frdr_bound_records, render
from src.metrics import DIAMETERS_MM


def _payload(text: str) -> dict:
    line = text.split("\n", 1)[0]
    assert line.startswith('META_B64 = "')
    return json.loads(gzip.decompress(base64.b64decode(line.split('"')[1])))


def test_render_is_deterministic_and_parameterized():
    payload = {"kaggle_images": [], "frdr_entries": [], "ucl_entries": []}
    a, meta = render("extract2", "alice", payload)
    b, _ = render("extract2", "alice", payload)
    assert a == b and _payload(a) == payload
    assert meta["id"] == "alice/soil-psd-tilemil-extract-v2" and meta["is_private"] and meta["enable_internet"]
    _, tmeta = render("train3", "alice", {"frdr_bounds": [], "ucl_dev_labels": []})
    assert tmeta["kernel_sources"] == ["alice/soil-psd-tilemil-extract-v2"] and not tmeta["enable_internet"]


def test_b2_only_keeps_b2_code_path_and_drops_other_variants():
    full, _ = render("train3", "x", {})
    short, _ = render("train3", "x", {}, b2_only=True)
    ast.parse(short)
    assert 'VARIANTS = {"B2_s10": ("base", [2, 4, 10], False)}' in short
    assert '"B0":' not in short and 'b0 = RES["B0"]' not in short
    # everything defining data, model, loss and evaluation is untouched
    shared = full.split("\nRES = {}")[0].split("\n", 1)[1]
    assert shared in short


def test_base_only_drops_large_encoder_only():
    short, _ = render("extract2", "x", {}, base_only=True)
    ast.parse(short)
    enc_loop = short.split("ENC = ")[1].split("\n")[1]
    assert '"facebook/dinov2-base"' in enc_loop and "dinov2-large" not in enc_loop
    with pytest.raises(ValueError):
        render("extract2", "x", {}, b2_only=True)


def test_frdr_bound_records_layout(tmp_path):
    cuts = ["0_002", "0_0063", "0_02", "0_063", "0_2", "0_63", "2", "6_3", "20", "63", "200"]
    row = {"sample_id": "7", **{f"low_{c}": float(i) for i, c in enumerate(cuts)},
           **{f"high_{c}": float(i + 1) for i, c in enumerate(cuts)}}
    pd.DataFrame([row]).to_csv(tmp_path / "b.csv", index=False)
    rec = frdr_bound_records(tmp_path / "b.csv")[0]
    assert rec["sample_id"] == "0007" and rec["lo_0.63"] == 5.0 and rec["hi_200"] == 11.0


def test_frdr_selection_uses_first_image_of_up_to_four_dry_trays_and_one_moist(tmp_path):
    rows = []
    for tray in (3, 1, 2, 5, 4):                                  # 5 dry trays, unsorted
        for idx in (2, 1):
            rows.append((12, f"x/0012_bulk_dry_tray{tray:03d}_{idx:02d}.jpg", "dry"))
    rows += [(12, "x/0012_bulk_moist_tray009_01.jpg", "moist"), (12, "x/0012_bulk_moist_tray010_01.jpg", "moist"),
             (13, "x/0013_ballast_dry_tray001_01.jpg", "dry"),    # ballast excluded
             (14, "x/0014_splitspoon_dry_tray001_01.jpg", "dry")]  # no bounds -> excluded
    df = pd.DataFrame(rows, columns=["sample_id", "image_path", "dry_or_moist"])
    df.to_csv(tmp_path / "fine.csv", index=False)
    df.iloc[:2].to_csv(tmp_path / "coarse.csv", index=False)      # duplicate rows are de-duplicated
    pd.DataFrame({"sample_id": ["0012", "0013"]}).to_csv(tmp_path / "bounds.csv", index=False)
    out = frdr_entries(tmp_path / "fine.csv", tmp_path / "coarse.csv", tmp_path / "bounds.csv")
    names = [e["source_name"] for e in out]
    assert names == ["0012_bulk_dry_tray001_01.jpg", "0012_bulk_dry_tray002_01.jpg", "0012_bulk_dry_tray003_01.jpg",
                     "0012_bulk_dry_tray004_01.jpg", "0012_bulk_moist_tray009_01.jpg"]
    assert all(e["url"].endswith(e["source_name"]) for e in out)


def test_ucl_parts_exclude_sealed_ids_and_give_interval_labels():
    entries = [{"name": f"GongD{i}_IMG_000{i}_24mm.JPG", "is_dir": False, "compressed_bytes": 1,
                "uncompressed_bytes": 1, "compression_method": 8, "crc32": 0, "local_header_offset": i}
               for i in (1, 2, 3)]
    entries.append({**entries[0], "name": "GongD1_IMG_0001_48mm.JPG"})   # zoomed view ignored
    bins = {i: [0] * 5 + [10, 20, 30, 20, 10, 10, 0, 0, 0, 0] for i in (1, 2, 3)}
    ucl, labels = ucl_parts({"all_entries": entries}, bins, sealed={2})
    assert [u["sample_id"] for u in ucl] == ["UCL001", "UCL003"]
    lo, hi = np.array(labels[0]["lo"]), np.array(labels[0]["hi"])
    assert (lo <= hi + 1e-9).all() and lo[3] == pytest.approx(hi[3]) and lo[6] == pytest.approx(hi[6])


def test_interval_bounds_are_exact_at_measured_sieves_and_bracket_elsewhere():
    knots = np.array([0.08, 0.63, 2.0, 20.0, 80.0])
    cdf = np.array([5.0, 30.0, 60.0, 90.0, 100.0])
    lo, hi = interval_cdf(knots, cdf)
    i063, i2, i20 = (list(np.round(DIAMETERS_MM, 4)).index(v) for v in (0.63, 2.0, 20.0))
    assert lo[i063] == hi[i063] == 30.0 and lo[i2] == hi[i2] == 60.0 and lo[i20] == hi[i20] == 90.0
    assert (lo <= hi).all() and (np.diff(lo) >= 0).all() and (np.diff(hi) >= 0).all()
