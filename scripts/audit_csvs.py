"""Usage: python scripts/audit_csvs.py [--data-dir data]"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audit import audit_dataset, write_audit_report

def main() -> int:
    parser = argparse.ArgumentParser(description="Audit official Kaggle GSD images, CSV and mapping")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "artifacts")
    parser.add_argument("--skip-image-headers", action="store_true")
    args = parser.parse_args()
    result = audit_dataset(args.data_dir, check_images=not args.skip_image_headers)
    write_audit_report(result, args.output_dir)
    print(f"Dataset audit: {result['status']}; {len(result['errors'])} errors, "
          f"{len(result['warnings'])} warnings. See {args.output_dir / 'data_audit.md'}")
    for error in result["errors"][:12]:
        print(f"  ERROR: {error}")
    return 0 if result["status"] == "STRUCTURAL_PASS" else 2

if __name__ == "__main__":
    raise SystemExit(main())
