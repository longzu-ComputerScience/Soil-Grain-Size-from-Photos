"""Offline, CPU-only demonstration of the B2 MIL head on synthetic tile bags.

Runs the historical ``train_predict`` / ``ens`` code (loaded from the kernel
template by ``src.b2_template``) on random 1539-d "tile embeddings"
(1536 DINOv2 features + 3 scale flags). Half of the training soils have exact
labels (lo == hi), the other half interval labels, mirroring Kaggle + FRDR.
It shows the data flow and output constraints only; the numbers say nothing
about real accuracy.

    python scripts/demo_b2_head_synthetic.py [--soils 40] [--epochs 5]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.b2_template import load_b2_head  # noqa: E402


def synthetic_bags(n: int, rng: np.random.Generator, dim: int = 1539):
    """Bags whose mean feature shifts with a latent 'coarseness'; labels follow it."""
    z = rng.uniform(-1, 1, n)
    bags = []
    for zi in z:
        x = rng.normal(0, 1, (int(rng.integers(20, 80)), dim)).astype(np.float32)
        x[:, :8] += zi
        x[:, -3:] = 0
        x[np.arange(len(x)), 1536 + rng.integers(0, 3, len(x))] = 1.0   # one-hot scale flag per tile
        bags.append(x)
    logd = np.log10([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200])
    centre = -1.0 + 1.2 * z                                              # median log10 size
    cdf = 1 / (1 + np.exp(-(logd[None] - centre[:, None]) * 2.5))
    cdf[:, -1] = 1.0
    return bags, np.maximum.accumulate(cdf, 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synthetic CPU run of the historical B2 MIL head.")
    ap.add_argument("--soils", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=5)
    a = ap.parse_args(argv)
    head = load_b2_head("cpu")
    rng = np.random.default_rng(0)
    bags, y = synthetic_bags(a.soils + 8, rng)
    lo, hi = y.copy(), y.copy()
    half = a.soils // 2
    lo[half:a.soils, :5] = np.clip(y[half:a.soils, :5] - 0.1, 0, 1)     # interval-censored fine cutoffs
    hi[half:a.soils, :5] = np.clip(y[half:a.soils, :5] + 0.1, 0, 1)
    tr, te = slice(0, a.soils), slice(a.soils, None)
    pred = np.mean([head.train_predict(bags[tr], lo[tr], hi[tr], bags[te], s, epochs=a.epochs) for s in (0, 1, 2)], 0)
    ok = (np.diff(pred, axis=1) >= -1e-7).all() and np.allclose(pred[:, -1], 1) and (pred >= 0).all()
    emd = head.emd(y[te], pred)
    print(f"held-out synthetic soils: {len(pred)}  mean EMD {emd.mean():.2f}  constraints {'OK' if ok else 'VIOLATED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
