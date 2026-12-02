import numpy as np
from src.postprocess import enforce_gsd_constraints

def test_enforce_gsd_constraints():
    pred = np.array([[10, 5, 120, 50, 40, 60, 70, 80, 90, 95, 99]], dtype=float)
    out = enforce_gsd_constraints(pred)
    assert out.shape == (1, 11)
    assert np.all((0 <= out) & (out <= 100))
    assert np.all(np.diff(out, axis=1) >= 0)
    assert out[0, -1] == 100
