import numpy as np
import pytest
from src.metrics import LOG_INTERVAL_WEIGHTS, competition_metric, sample_emd

def test_identical_curves_score_zero():
    y = np.array([[10,20,30,40,50,60,70,80,90,95,100]], dtype=float)
    assert competition_metric(y,y) == 0

def test_exact_single_interval_emd():
    true = np.array([0]*10+[100],dtype=float)
    pred = np.array([10]+[0]*9+[100],dtype=float)
    assert sample_emd(true,pred)[0] == pytest.approx(10 * LOG_INTERVAL_WEIGHTS[0])

def test_metric_mean_over_samples_and_log_diameters():
    true = np.array([[0]*10+[100], [0]*10+[100]],dtype=float)
    pred = np.array([[10]*10+[100], [0]*10+[100]],dtype=float)
    assert competition_metric(true,pred) == pytest.approx(5 * np.log10(200/0.002))

def test_metric_rejects_mismatch_and_nan():
    with pytest.raises(ValueError): competition_metric(np.zeros((2,11)),np.zeros((3,11)))
    with pytest.raises(ValueError): competition_metric(np.zeros((1,11)),np.full((1,11),np.nan))
