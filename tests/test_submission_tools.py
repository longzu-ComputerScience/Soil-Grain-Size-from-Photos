"""Offline tests for the submission formatter and validator (synthetic data only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.make_submission import format_submission, main as make_main, normalize_id, to_csv_bytes
from scripts.validate_submission import validate
from src.constants import TARGET_COLUMNS


def _template(ids):
    return pd.DataFrame({"sample_id": ids, **{c: 0.0 for c in TARGET_COLUMNS}})


def _predictions(ids, rng):
    raw = np.sort(rng.uniform(-5, 105, (len(ids), 11)), axis=1)
    raw[:, 3] = raw[:, 2] - 1.0          # one non-monotone step to be projected
    return pd.DataFrame(raw, columns=TARGET_COLUMNS).assign(sample_id=ids)[["sample_id", *TARGET_COLUMNS]]


def test_normalization_matches_historical_rule():
    assert normalize_id(" HPC_Münster_BS6_9,0-10m ") == "HPC_Muenster_BS6_9_0-10m"


def test_format_restores_template_order_and_constraints():
    rng = np.random.default_rng(0)
    template = _template(["HPC_Muenster_BS6_9_0-10m", "B", "A"])
    preds = _predictions(["A", "HPC_Münster_BS6_9,0-10m", "B"], rng)
    out = format_submission(preds, template)
    assert out.sample_id.tolist() == template.sample_id.tolist()
    x = out[TARGET_COLUMNS].to_numpy()
    assert (x >= 0).all() and (x <= 100).all() and (np.diff(x, axis=1) >= 0).all() and (x[:, -1] == 100).all()


def test_missing_and_colliding_ids_are_rejected():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="missing"):
        format_submission(_predictions(["A"], rng), _template(["A", "B"]))
    with pytest.raises(ValueError, match="collision"):
        format_submission(_predictions(["X,1", "X_1"], rng), _template(["X_1"]))


def test_crlf_bytes_and_cli_round_trip(tmp_path):
    rng = np.random.default_rng(2)
    template = _template(["A", "B"])
    template.to_csv(tmp_path / "tpl.csv", index=False)
    _predictions(["B", "A"], rng).to_csv(tmp_path / "pred.csv", index=False)
    out = tmp_path / "sub.csv"
    assert make_main(["--predictions", str(tmp_path / "pred.csv"), "--template", str(tmp_path / "tpl.csv"),
                      "--out", str(out)]) == 0
    data = out.read_bytes()
    assert b"\r\n" in data and data.count(b"\n") == data.count(b"\r\n")
    assert validate(out, tmp_path / "tpl.csv") == 2
    assert to_csv_bytes(pd.read_csv(out), "lf").count(b"\r") == 0
    with pytest.raises(SystemExit):   # refuses to overwrite without --force
        make_main(["--predictions", str(tmp_path / "pred.csv"), "--template", str(tmp_path / "tpl.csv"),
                   "--out", str(out)])


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.assign(**{"200": 99.0}), "200 mm"),
    (lambda d: d.assign(**{"0.002": 101.0}), "outside"),
    (lambda d: d.assign(**{"2": 0.0}), "decreases"),
    (lambda d: pd.concat([d, d.iloc[:1]]), "duplicate"),
])
def test_validator_rejects_invalid_files(tmp_path, mutate, message):
    good = pd.DataFrame({"sample_id": ["A", "B"], **{c: float(i * 10) for i, c in enumerate(TARGET_COLUMNS)}})
    good["200"] = 100.0
    path = tmp_path / "bad.csv"
    mutate(good).to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        validate(path)
