"""Format raw model predictions into an official submission CSV.

Public, explicit-path version of the competition-phase formatter
(`make_final_submission.py --stage-only`). The algorithm is unchanged:

1. read raw predictions (first column or ``sample_id`` = soil ID, then the 11 targets);
2. match IDs to the official template after the historical normalization
   (``ü``->``ue``, ``Ü``->``Ue``, ``,``->``_``, strip);
3. restore the template's IDs and row order;
4. project curves onto the PSD constraints (clip to [0, 100], running max,
   200 mm = 100) and validate them.

The competition uploads were written by pandas on Windows, so lines end in
CRLF. ``--newline crlf`` (the default) reproduces the historical bytes exactly.

    python scripts/make_submission.py --predictions runs/test_B2_s10.csv \
        --template data/sample_submission.csv --out runs/submission_b2.csv
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.constants import TARGET_COLUMNS  # noqa: E402
from src.data import load_test_template  # noqa: E402
from src.postprocess import enforce_gsd_constraints  # noqa: E402
from src.submission_risk import prediction_collapse_audit  # noqa: E402
from src.validation import validate_curves  # noqa: E402

NEWLINES = {"crlf": "\r\n", "lf": "\n"}


def normalize_id(s: str) -> str:
    return s.replace("ü", "ue").replace("Ü", "Ue").replace(",", "_").strip()


def format_submission(predictions: pd.DataFrame, template: pd.DataFrame) -> pd.DataFrame:
    """Align raw predictions to the template and apply the GSD constraints."""
    df = predictions.copy()
    idcol = "sample_id" if "sample_id" in df.columns else df.columns[0]
    df[idcol] = df[idcol].astype(str)
    df = df.set_index(idcol)
    lookup: dict[str, str] = {}
    for raw in df.index:
        key = normalize_id(raw)
        if key in lookup:
            raise ValueError(f"normalized ID collision: {lookup[key]!r} vs {raw!r}")
        lookup[key] = raw
    missing = [s for s in template.sample_id.astype(str) if normalize_id(s) not in lookup]
    if missing:
        raise ValueError(f"predictions missing template IDs: {missing}")
    rows = [lookup[normalize_id(s)] for s in template.sample_id.astype(str)]
    curves = enforce_gsd_constraints(df.loc[rows, TARGET_COLUMNS].to_numpy(float))
    validate_curves(curves)
    out = template.copy()
    out[list(template.columns[1:])] = curves
    if out.columns.tolist() != template.columns.tolist() or out.sample_id.tolist() != template.sample_id.tolist():
        raise ValueError("schema/order mismatch")
    return out


def to_csv_bytes(frame: pd.DataFrame, newline: str = "crlf") -> bytes:
    return frame.to_csv(index=False, lineterminator=NEWLINES[newline]).encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Format raw predictions into a submission CSV.")
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--template", type=Path, required=True, help="official sample_submission.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--newline", choices=sorted(NEWLINES), default="crlf")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    a = ap.parse_args(argv)
    if a.out.exists() and not a.force:
        raise SystemExit(f"refusing to overwrite {a.out} (use --force)")
    out = format_submission(pd.read_csv(a.predictions), load_test_template(a.template))
    data = to_csv_bytes(out, a.newline)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(data)
    from scripts.validate_submission import validate  # same checks as the CLI validator
    validate(a.out, a.template)
    audit = prediction_collapse_audit(out[TARGET_COLUMNS].to_numpy(float))
    print(f"wrote {a.out}  sha256={hashlib.sha256(data).hexdigest()}")
    print(f"unique curves {audit['unique_curves']}/{audit['n_test_samples']}  flag={audit['flag']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
