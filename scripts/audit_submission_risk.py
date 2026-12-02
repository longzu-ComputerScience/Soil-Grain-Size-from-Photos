"""Unlabelled prediction-risk audit for submission candidates.

A valid CSV is necessary but not sufficient. This audit flags prediction
collapse (many test soils receiving the same curve, as happened with EXP-012),
reports the spread between test curves and the range of predicted passing
fractions. It never uses or infers hidden test labels and is not a score.

Same ``audit_candidate`` logic as the competition-phase script; the mode that
re-audited three historical files from a private folder is omitted.

    python scripts/audit_submission_risk.py --template data/sample_submission.csv \
        --candidate runs/submission_b2.csv [--candidate other.csv] [--output runs/risk.json]

Exit code 1 if any candidate is flagged HIGH_RISK_PREDICTION_COLLAPSE.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.constants import TARGET_COLUMNS  # noqa: E402
from src.data import load_test_template  # noqa: E402
from src.metrics import sample_emd  # noqa: E402
from src.submission_risk import prediction_collapse_audit  # noqa: E402
from src.validation import validate_curves  # noqa: E402


def audit_candidate(path: Path, template: pd.DataFrame) -> dict:
    frame = pd.read_csv(path, dtype={"sample_id": str})
    if frame.columns.tolist() != template.columns.tolist():
        raise ValueError(f"Submission schema invalid for {path}")
    if frame.sample_id.tolist() != template.sample_id.tolist():
        raise ValueError(f"Submission sample ordering invalid for {path}")
    curves = frame[TARGET_COLUMNS].to_numpy(float)
    validate_curves(curves)
    audit = prediction_collapse_audit(curves)
    pairwise = np.array([sample_emd(curves[i], curves[j])[0]
                         for i in range(len(curves)) for j in range(i + 1, len(curves))])
    audit["pairwise_curve_emd"] = {"median": float(np.median(pairwise)), "min": float(pairwise.min()),
                                   "max": float(pairwise.max())}
    audit["passing_fraction_ranges_percent"] = {
        cutoff: {"min": float(frame[cutoff].min()), "max": float(frame[cutoff].max()),
                 "mean": float(frame[cutoff].mean())} for cutoff in TARGET_COLUMNS
    }
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unlabelled prediction-risk audit.")
    ap.add_argument("--template", type=Path, required=True, help="official sample_submission.csv")
    ap.add_argument("--candidate", action="append", type=Path, required=True, help="CSV to audit (repeatable)")
    ap.add_argument("--output", type=Path, default=None)
    a = ap.parse_args(argv)
    template = load_test_template(a.template)
    checks = {str(p): audit_candidate(p, template) for p in a.candidate}
    flagged = [n for n, r in checks.items() if r["flag"] == "HIGH_RISK_PREDICTION_COLLAPSE"]
    summary = {"comparison": checks, "warnings": [f"{n}: HIGH_RISK_PREDICTION_COLLAPSE" for n in flagged],
               "scope": "unlabelled risk audit; not a performance estimate or automatic promotion"}
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(text, encoding="utf-8")
    print(text)
    return int(bool(flagged))


if __name__ == "__main__":
    raise SystemExit(main())
