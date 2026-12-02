"""Download after signing in to Kaggle and accepting competition rules."""
from __future__ import annotations
import argparse
import shutil
from pathlib import Path

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    try:
        import kagglehub
        source = Path(kagglehub.competition_download("soil-grain-size-from-photos"))
    except Exception as exc:
        print(f"Kaggle download blocked: {type(exc).__name__}: {exc}")
        print("Sign in to Kaggle, accept the competition rules and configure authentication.")
        return 2
    args.data_dir.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        destination = args.data_dir / path.name
        if path.is_dir():
            shutil.copytree(path, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(path, destination)
    print(f"Competition files copied to {args.data_dir}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
