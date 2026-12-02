"""Level-1 artifact verification for the recorded competition results.

Every check is optional and runs only when you pass its inputs. None of the
inputs are distributed with this repository (see docs/reproduction.md).

  --submissions-dir DIR   hash every *.csv in DIR and match it against results/submissions.csv
  --predictions CSV       raw B2 predictions (test_B2_s10.csv); with --template, rebuild
  --template CSV          the official sample_submission.csv
                          and compare the rebuilt bytes with the recorded upload SHA-256
  --oof CSV --labels CSV  recompute the Kaggle LOSO mean EMD from out-of-fold predictions

    python scripts/verify_artifacts.py --predictions runs/test_B2_s10.csv --template data/sample_submission.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.constants import TARGET_COLUMNS  # noqa: E402
from src.data import load_labels, load_test_template  # noqa: E402
from src.metrics import competition_metric  # noqa: E402
from scripts.make_submission import format_submission, to_csv_bytes  # noqa: E402

RESULTS = ROOT / "results"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_submissions(folder: Path) -> list[str]:
    known = pd.read_csv(RESULTS / "submissions.csv")
    by_hash = dict(zip(known.upload_sha256, known.model))
    lines = []
    for f in sorted(folder.glob("*.csv")):
        h = sha256(f.read_bytes())
        lines.append(f"{f.name}: {by_hash.get(h, 'NOT A RECORDED UPLOAD')}  ({h[:16]}...)")
    return lines


def rebuild_upload(predictions: Path, template: Path) -> tuple[str, str]:
    data = to_csv_bytes(format_submission(pd.read_csv(predictions), load_test_template(template)), "crlf")
    expected = json.loads((RESULTS / "winning_artifact.json").read_text(encoding="utf-8"))["upload_sha256"]
    return sha256(data), expected


def loso_score(oof: Path, labels: Path) -> float:
    y = load_labels(labels).set_index("sample_id")
    o = pd.read_csv(oof, index_col=0)
    o.index = o.index.astype(str)
    return competition_metric(y.loc[o.index, TARGET_COLUMNS].to_numpy(float), o[TARGET_COLUMNS].to_numpy(float))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify recorded competition artifacts.")
    ap.add_argument("--submissions-dir", type=Path)
    ap.add_argument("--predictions", type=Path)
    ap.add_argument("--template", type=Path)
    ap.add_argument("--oof", type=Path)
    ap.add_argument("--labels", type=Path)
    a = ap.parse_args(argv)
    ok = True
    ran = False
    if a.submissions_dir:
        ran = True
        print("\n".join(check_submissions(a.submissions_dir)))
    if a.predictions and a.template:
        ran = True
        got, want = rebuild_upload(a.predictions, a.template)
        ok &= got == want
        print(f"B2 upload rebuild: {'MATCH' if got == want else 'MISMATCH'}  {got}")
    if a.oof and a.labels:
        ran = True
        print(f"LOSO mean EMD: {loso_score(a.oof, a.labels):.5f}")
    if not ran:
        ap.error("nothing to verify: pass --submissions-dir, --predictions/--template or --oof/--labels")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
