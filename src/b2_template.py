"""Load the B2 MIL head directly from the competition-phase kernel template.

``scripts/kaggle_tilemil/train3_kernel_src.py`` is the code that trained the
EXP-027 B2 submission on Kaggle. It is a script with Kaggle paths, so it cannot
be imported. This helper extracts only the model/loss/training definitions by
AST (``MIL``, ``loss_fn``, ``pad``, ``train_predict``, ``ens``, ``emd``,
``iemd``, ``soil_folds``) and executes them on a chosen device. The code
that runs is therefore the historical code, not a re-implementation.

Requires PyTorch. Intended for offline demonstrations and tests on synthetic
bags; real B2 training needs the DINOv2 tile embeddings (see docs/reproduction.md).
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

TEMPLATE = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_tilemil" / "train3_kernel_src.py"
NAMES = ("MIL", "loss_fn", "pad", "train_predict", "ens", "emd", "iemd", "soil_folds")


def load_b2_head(device: str = "cpu") -> SimpleNamespace:
    import hashlib

    import numpy as np
    import torch
    import torch.nn as nn

    source = TEMPLATE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    defs = {n.name: ast.get_source_segment(source, n) for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in NAMES}
    missing = set(NAMES) - set(defs)
    if missing:
        raise RuntimeError(f"template is missing {sorted(missing)}")
    cuts = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]
    lw = np.diff(np.log10(np.array([float(c) for c in cuts])))
    ns: dict = {"np": np, "torch": torch, "nn": nn, "hashlib": hashlib, "dev": device, "CUTS": cuts, "LW": lw,
                "W11": torch.tensor(np.r_[lw, 0.0], dtype=torch.float32, device=device)}
    for name in NAMES:
        exec(compile(defs[name], str(TEMPLATE), "exec"), ns)  # noqa: S102 - trusted repository source
    return SimpleNamespace(**{n: ns[n] for n in NAMES}, CUTS=cuts, LW=lw)
