"""Validate a competition submission CSV.

Applies the same rules as the competition-phase validator (exact column
order, unique IDs, finite values, range [0, 100], non-decreasing cumulative
curves, 200 mm == 100). It raises explicit errors instead of using bare
``assert`` statements, which Python skips under ``-O``. It can also compare
IDs and row order with the official template.

    python scripts/validate_submission.py path/to/submission.csv
    python scripts/validate_submission.py path/to/submission.csv --template data/sample_submission.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]


def validate(path: Path, template: Path | None = None) -> int:
    df = pd.read_csv(path)
    if list(df.columns) != ["sample_id", *TARGETS]:
        raise ValueError(f"unexpected columns: {list(df.columns)}")
    if not df["sample_id"].is_unique:
        raise ValueError("duplicate sample_id")
    x = df[TARGETS].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("non-finite values")
    if not ((0 <= x) & (x <= 100)).all():
        raise ValueError("values outside [0, 100]")
    if not (np.diff(x, axis=1) >= -1e-12).all():
        raise ValueError("cumulative curve decreases")
    if not np.allclose(x[:, -1], 100.0):
        raise ValueError("200 mm column must equal 100")
    if template is not None:
        ids = pd.read_csv(template)["sample_id"].astype(str).tolist()
        if df["sample_id"].astype(str).tolist() != ids:
            raise ValueError("sample_id set/order differs from the template")
    return len(df)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate a submission CSV.")
    ap.add_argument("submission", type=Path)
    ap.add_argument("--template", type=Path, default=None)
    a = ap.parse_args(argv)
    n = validate(a.submission, a.template)
    print(f"OK: {a.submission} ({n} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
