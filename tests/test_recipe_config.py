"""The documented recipe (configs/exp027_b2.json) must match the executable B2 templates."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from src.constants import TARGET_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs" / "exp027_b2.json").read_text(encoding="utf-8"))
EXTRACT = (ROOT / "scripts" / "kaggle_tilemil" / "extract_v2_kernel_src.py").read_text(encoding="utf-8")
TRAIN = (ROOT / "scripts" / "kaggle_tilemil" / "train3_kernel_src.py").read_text(encoding="utf-8")


def _literal(src: str, name: str):
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def test_targets_match_competition_order():
    assert [float(c) for c in TARGET_COLUMNS] == CFG["targets_mm"]


def test_preprocessing_constants_match_extraction_template():
    pre = CFG["preprocessing"]
    assert _literal(EXTRACT, "SCALES") == {int(k): v for k, v in pre["target_psf_mm"].items()}
    assert sorted(_literal(EXTRACT, "SCALES")) == pre["scales_px_per_mm"]
    assert _literal(EXTRACT, "SRC_PSF") == pre["source_psf_mm"]
    assert _literal(EXTRACT, "TILE") == pre["tile_px"]
    assert _literal(EXTRACT, "STRIDE") == {int(k): v for k, v in pre["stride_px"].items()}
    assert _literal(EXTRACT, "MAX_TILES") == {int(k): v for k, v in pre["max_tiles_per_image"].items()}
    assert "mean() < 0.10" in EXTRACT and "native_ppm < s * 0.95" in EXTRACT
    for s, fov in pre["tile_field_of_view_mm"].items():
        assert abs(pre["tile_px"] / int(s) - fov) < 1e-9
    assert '"facebook/dinov2-base"' in EXTRACT


def test_head_constants_match_training_template():
    head = CFG["head"]
    sig = re.search(r"def train_predict\(Xtr, lo, hi, Xev, seed, epochs=(\d+), T=(\d+), bs=(\d+)\)", TRAIN)
    assert sig and tuple(map(int, sig.groups())) == (head["epochs"], head["train_tiles_per_bag"], head["batch_soils"])
    assert (head["lr"], head["weight_decay"]) == (1e-3, 1e-2)
    assert "AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)" in TRAIN
    assert "OneCycleLR" in TRAIN
    assert "pad(Xev[i:i + 32], 384, rng, False)" in TRAIN and head["eval_tiles_per_bag"] == 384
    assert "def ens(Xtr, lo, hi, Xev, seeds=(0, 1, 2)):" in TRAIN and head["seeds"] == [0, 1, 2]
    assert "nn.Dropout(p)" in TRAIN and "d=256, p=0.25" in TRAIN and "nn.Linear(d, 128)" in TRAIN
    assert '"B2_s10": ("base", [2, 4, 10], False)' in TRAIN


def test_frdr_fold_rule_matches_training_template():
    assert 'seed=20261110' in TRAIN and 'f"{seed}:{ids[i]}"' in TRAIN
