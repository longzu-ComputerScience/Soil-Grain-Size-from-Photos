import numpy as np
import pytest
from src.frdr_interval_loss import interval_emd_lower_bound
from src.metrics import sample_emd

def test_bounds_zero_when_prediction_inside():
    p=np.array([[0,0,10,40,50,70,80,90,90,100,100]],float)
    lo=np.array([[0,0,0,40,40,70,80,80,80,100,100]],float)
    hi=np.array([[40,40,40,60,70,70,80,100,100,100,100]],float)
    assert interval_emd_lower_bound(p,lo,hi)[0]==pytest.approx(0)

def test_loss_is_lower_bound_of_full_emd():
    truth=np.array([[10,15,30,50,60,70,80,90,90,100,100]],float)
    pred=np.array([[0,5,20,40,50,60,80,95,100,100,100]],float)
    lo=np.array([[0,0,0,40,40,70,80,80,80,100,100]],float)
    hi=np.array([[40,40,40,60,70,70,80,100,100,100,100]],float)
    r=interval_emd_lower_bound(pred,lo,hi)
    assert 0<r[0]<=sample_emd(truth,pred)[0]+1e-9
    with pytest.raises(ValueError):
        interval_emd_lower_bound(pred,hi,lo)
