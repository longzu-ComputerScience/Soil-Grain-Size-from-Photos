"""The historical B2 head runs offline on CPU (skipped when PyTorch is not installed)."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.demo_b2_head_synthetic import synthetic_bags  # noqa: E402
from src.b2_template import load_b2_head  # noqa: E402


def test_head_outputs_valid_cdfs_and_interval_loss_is_zero_inside_bounds():
    head = load_b2_head("cpu")
    bags, y = synthetic_bags(12, np.random.default_rng(1))
    pred = head.train_predict(bags[:10], y[:10], y[:10], bags[10:], seed=0, epochs=2)
    assert pred.shape == (2, 11)
    assert (np.diff(pred, axis=1) >= -1e-7).all() and np.allclose(pred[:, -1], 1.0) and (pred >= 0).all()
    F = torch.tensor(y[:3], dtype=torch.float32)
    inside = head.loss_fn(F, F - 0.05, F + 0.05, torch.ones(3))
    outside = head.loss_fn(F, F + 0.2, F + 0.3, torch.ones(3))
    assert float(inside) == pytest.approx(0.0, abs=1e-7) and float(outside) > 0


def test_seed_determinism_on_cpu():
    head = load_b2_head("cpu")
    bags, y = synthetic_bags(10, np.random.default_rng(2))
    a = head.train_predict(bags[:8], y[:8], y[:8], bags[8:], seed=0, epochs=1)
    b = head.train_predict(bags[:8], y[:8], y[:8], bags[8:], seed=0, epochs=1)
    assert np.allclose(a, b)


def test_soil_folds_partition_ids():
    head = load_b2_head("cpu")
    ids = [f"{i:04d}" for i in range(23)]
    folds = head.soil_folds(ids)
    assert sorted(np.concatenate(folds).tolist()) == list(range(23)) and len(folds) == 5
