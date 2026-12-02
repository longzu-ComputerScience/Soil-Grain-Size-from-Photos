"""Mean/median LOSO baselines from official dataset; all features fold-independent."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audit import audit_dataset
from src.baselines import constant_predictor, run_constant_loso
from src.constants import TARGET_COLUMNS
from src.data import find_data_paths, load_labels, load_test_template
from src.validation import validate_curves

FIELDS = ["id","status","hypothesis","baseline","primary_change","cv_protocol",
          "mean_score","score_std","runtime_sec","notes"]

def update_log(path: Path, experiments: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    old = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            old = list(csv.DictReader(handle))
    by_id = {row["id"]: row for row in old}
    for row in experiments:
        by_id[row["id"]] = {field: row.get(field, "") for field in FIELDS}
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(by_id.values())
    tmp.replace(path)

def main() -> int:
    parser = argparse.ArgumentParser(description="Leakage-safe GSD constant baselines")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "runs" / "artifacts")
    parser.add_argument("--log", type=Path, default=ROOT / "runs" / "results.csv")
    args = parser.parse_args()
    audit = audit_dataset(args.data_dir, check_images=False)
    if audit["status"] != "STRUCTURAL_PASS":
        print(f"Refusing CV: dataset audit status {audit['status']}: {audit['errors'][:3]}", file=sys.stderr)
        return 2
    paths = find_data_paths(args.data_dir)
    labels = load_labels(paths.labels)
    template = load_test_template(paths.sample_submission)
    ids = labels["sample_id"].astype(str).tolist()
    y = labels[TARGET_COLUMNS].to_numpy(dtype=float)
    validate_curves(y)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    test_predictions = {}
    for number, method in enumerate(("mean", "median")):
        result = run_constant_loso(y, ids, method)
        out = pd.DataFrame(result.oof, columns=TARGET_COLUMNS)
        out.insert(0, "sample_id", ids)
        out["sample_emd"] = result.scores
        oof_file = args.artifacts_dir / f"oof_{method}.csv"
        out.to_csv(oof_file, index=False)
        test_preds = np.tile(constant_predictor(y, method), (len(template), 1))
        validate_curves(test_preds)
        submission = pd.DataFrame(test_preds, columns=list(template.columns[1:]))
        submission.insert(0, "sample_id", template["sample_id"])
        candidate = args.artifacts_dir / f"candidate_{method}.csv"
        submission.to_csv(candidate, index=False)
        test_predictions[method] = str(candidate)
        print(f"EXP-{number:03d} {method} LOSO EMD = {result.mean_emd:.6f} "
              f"(per-sample std={result.std_emd:.6f})")
        rows.append({
            "id": f"EXP-{number:03d}", "status": "COMPLETE",
            "hypothesis": f"Constant training-fold {method} GSD baseline",
            "baseline": "NONE" if number == 0 else "EXP-000",
            "primary_change": f"training-fold {method} of GSD",
            "cv_protocol": "LOSO_by_sample_id",
            "mean_score": f"{result.mean_emd:.9f}",
            "score_std": f"{result.std_emd:.9f}", "runtime_sec": "",
            "notes": f"{len(ids)} samples; OOF={oof_file.name}; no image features",
        })
    update_log(args.log, rows)
    (args.artifacts_dir / "baseline_summary.json").write_text(
        json.dumps({"n_samples": len(ids), "results": rows,
                    "candidate_files": test_predictions}, indent=2), encoding="utf-8"
    )
    print(f"Recorded results: {args.log}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
