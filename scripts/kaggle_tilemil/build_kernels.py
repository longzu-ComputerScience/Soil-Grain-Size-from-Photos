"""Assemble private Kaggle GPU kernel folders for the EXP-026 / EXP-027 B2 pipeline.

The kernel templates in this folder are the competition-phase sources. This
builder prepends a compressed metadata payload (``META_B64``) and writes
``kernel.py`` plus ``kernel-metadata.json``. Push the result yourself with
``kaggle kernels push -p <out>``.

Stages (EXP-027 B2 = ``extract2`` then ``train3``):

  extract2  frozen DINOv2 tile embeddings, payload = manifest (``--meta``, see build_b2_manifest.py)
  train3    EXP-027 ablation sweep incl. B2_s10, payload = FRDR interval bounds + UCL-dev labels
  extract   EXP-026 v1 embeddings (needs the v1 manifest)
  train2    EXP-026 training sweep incl. ``multiscale_s2s4_attn_w1``

Differences from the competition-phase builder: the Kaggle owner, input paths
and kernel slugs are arguments instead of hard-coded values, and two opt-in
switches can shorten a B2 rerun without touching the B2 code path:
``--b2-only`` keeps only the B2_s10 variant in ``train3`` (drops B0/B1/B3 and
the B4 combination), and ``--base-only`` drops the DINOv2-large encoder from
``extract2``. Both edit the template by exact, asserted text anchors.

    python scripts/kaggle_tilemil/build_kernels.py extract2 runs/k_extract2 --owner YOUR_KAGGLE_USERNAME \
        --meta runs/meta_v2.json --base-only
    python scripts/kaggle_tilemil/build_kernels.py train3 runs/k_train3 --owner YOUR_KAGGLE_USERNAME \
        --meta runs/meta_v2.json --bounds runs/frdr_cdf_bounds.csv --b2-only
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CUTS = ["0_002", "0_0063", "0_02", "0_063", "0_2", "0_63", "2", "6_3", "20", "63", "200"]
NAMES = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]
COMPETITION = "soil-grain-size-from-photos"

SLUGS = {
    "extract": "soil-psd-tilemil-extract",
    "train2": "soil-psd-tilemil-exp026",
    "extract2": "soil-psd-tilemil-extract-v2",
    "train3": "soil-psd-tilemil-exp027",
}
TEMPLATES = {
    "extract": "extract_kernel_src.py",
    "train2": "train2_kernel_src.py",
    "extract2": "extract_v2_kernel_src.py",
    "train3": "train3_kernel_src.py",
}
UPSTREAM = {"train2": "extract", "train3": "extract2"}

# --b2-only: anchors in train3_kernel_src.py
_VARIANTS_OLD = ('VARIANTS = {"B0": ("base", [2, 4], False), "B1_moist": ("base", [2, 4], True),\n'
                 '            "B2_s10": ("base", [2, 4, 10], False), "B3_large": ("large", [2, 4], False)}\n')
_VARIANTS_NEW = 'VARIANTS = {"B2_s10": ("base", [2, 4, 10], False)}\n'
_ACCEPT_ANCHOR = 'b0 = RES["B0"]; accepted = []'
# --base-only: anchor in extract_v2_kernel_src.py
_ENC_OLD = 'for name, hf in (("base", "facebook/dinov2-base"), ("large", "facebook/dinov2-large"))}'
_ENC_NEW = 'for name, hf in (("base", "facebook/dinov2-base"),)}'


def frdr_bound_records(bounds_csv: Path) -> list[dict]:
    """Interval labels at the 11 competition cutoffs, exactly as embedded historically."""
    b = pd.read_csv(bounds_csv, dtype={"sample_id": str})
    return [{"sample_id": str(r.sample_id).zfill(4),
             **{f"lo_{n}": float(r[f"low_{c}"]) for c, n in zip(CUTS, NAMES)},
             **{f"hi_{n}": float(r[f"high_{c}"]) for c, n in zip(CUTS, NAMES)}} for _, r in b.iterrows()]


def patch_b2_only(body: str) -> str:
    if body.count(_VARIANTS_OLD) != 1 or body.count(_ACCEPT_ANCHOR) != 1:
        raise ValueError("train3 template anchors not found; refusing to patch")
    body = body.replace(_VARIANTS_OLD, _VARIANTS_NEW)
    head = body.split(_ACCEPT_ANCHOR)[0]
    return head + 'print("B2_s10 only (public --b2-only build); acceptance/B4 combination skipped", "done")\n'


def patch_base_only(body: str) -> str:
    if body.count(_ENC_OLD) != 1:
        raise ValueError("extract2 template anchor not found; refusing to patch")
    return body.replace(_ENC_OLD, _ENC_NEW)


def render(stage: str, owner: str, payload: dict, *, b2_only: bool = False, base_only: bool = False,
           upstream_slug: str | None = None) -> tuple[str, dict]:
    """Return (kernel.py text, kernel-metadata dict) without touching the filesystem."""
    body = (HERE / TEMPLATES[stage]).read_text(encoding="utf-8")
    if b2_only:
        if stage != "train3":
            raise ValueError("--b2-only applies to train3")
        body = patch_b2_only(body)
    if base_only:
        if stage != "extract2":
            raise ValueError("--base-only applies to extract2")
        body = patch_base_only(body)
    # mtime=0 makes builds byte-reproducible; the historical builder embedded the
    # current time in the gzip header (decoded payloads are identical either way).
    b64 = base64.b64encode(gzip.compress(json.dumps(payload).encode(), mtime=0)).decode()
    body = f'META_B64 = "{b64}"\n' + body
    is_train = stage in UPSTREAM
    sources = []
    if is_train:
        sources = [f"{owner}/{upstream_slug or SLUGS[UPSTREAM[stage]]}"]
    meta = {"id": f"{owner}/{SLUGS[stage]}", "title": SLUGS[stage], "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": not is_train,
            "dataset_sources": [], "competition_sources": [COMPETITION], "kernel_sources": sources}
    return body, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a private Kaggle kernel folder.")
    ap.add_argument("stage", choices=sorted(TEMPLATES))
    ap.add_argument("out", type=Path)
    ap.add_argument("--owner", required=True, help="your Kaggle username (kernels are created private)")
    ap.add_argument("--meta", type=Path, help="manifest JSON (meta_v2.json for extract2/train3, meta.json for extract)")
    ap.add_argument("--bounds", type=Path, help="FRDR interval bounds CSV (train2/train3)")
    ap.add_argument("--upstream-slug", default=None, help="override the extraction kernel slug used as input")
    ap.add_argument("--b2-only", action="store_true")
    ap.add_argument("--base-only", action="store_true")
    a = ap.parse_args(argv)
    if a.stage in ("extract", "extract2"):
        if a.meta is None:
            ap.error("--meta is required")
        payload = json.loads(a.meta.read_text(encoding="utf-8"))
    else:
        if a.bounds is None:
            ap.error("--bounds is required")
        payload = {"frdr_bounds": frdr_bound_records(a.bounds)}
        if a.stage == "train3":
            if a.meta is None:
                ap.error("--meta is required for train3 (UCL-dev evaluation labels)")
            payload["ucl_dev_labels"] = json.loads(a.meta.read_text(encoding="utf-8"))["ucl_dev_labels"]
    body, meta = render(a.stage, a.owner, payload, b2_only=a.b2_only, base_only=a.base_only,
                        upstream_slug=a.upstream_slug)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "kernel.py").write_text(body, encoding="utf-8")
    (a.out / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"built {a.stage} -> {a.out}  (push with: kaggle kernels push -p {a.out})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
