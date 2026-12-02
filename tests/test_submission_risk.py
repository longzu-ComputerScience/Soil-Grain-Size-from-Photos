"""Safeguards for identical candidate predictions (not accuracy tests)."""
import numpy as np
import pytest

from src.submission_risk import prediction_collapse_audit


def curves(n=5):
    # monotonic curves and correct final 100
    x = np.arange(11, dtype=float) * 10
    return np.vstack([x+i * np.linspace(0, 0.01, 11) * (1-x/100) for i in range(n)])


def test_many_exact_duplicates_flagged():
    matrix = curves(3)
    matrix = np.vstack([matrix[0], matrix[0], matrix[0], matrix[0], matrix[1], matrix[2]])
    result = prediction_collapse_audit(matrix)
    assert result["unique_curves"] == 3
    assert result["largest_identical_curve_group"] == 4
    assert result["flag"] == "HIGH_RISK_PREDICTION_COLLAPSE"


def test_unique_curves_no_duplicate_collapse_flag():
    result = prediction_collapse_audit(curves(10))
    assert result["unique_curves"] == 10
    assert result["flag"] == "NO_DUPLICATE_COLLAPSE_DETECTED"


def test_invalid_gsd_rejected():
    with pytest.raises(ValueError):
        prediction_collapse_audit(np.ones((2,11)) * 42)
    with pytest.raises(ValueError):
        prediction_collapse_audit(curves(1))


def test_file_audit_rejects_wrong_identity_order(tmp_path):
    import pandas as pd
    from scripts.audit_submission_risk import audit_candidate
    from src.constants import TARGET_COLUMNS

    frame = pd.DataFrame(curves(3), columns=TARGET_COLUMNS)
    frame.insert(0, "sample_id", ["A", "B", "C"])
    path = tmp_path / "candidate.csv"
    frame.iloc[::-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="ordering"):
        audit_candidate(path, frame)
    frame.to_csv(path, index=False)
    assert audit_candidate(path, frame)["unique_curves"] == 3
