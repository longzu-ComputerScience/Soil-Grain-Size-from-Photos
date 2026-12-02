import numpy as np
import pytest
from src.baselines import constant_predictor, run_constant_loso
from src.validation import leave_one_sample_out, validate_curves

def test_loso_keeps_duplicate_photo_ids_together():
    ids=["A","A","B","C","C"]
    folds=list(leave_one_sample_out(ids))
    assert len(folds)==3
    for train, valid in folds: assert not set(np.array(ids)[train]) & set(np.array(ids)[valid])
    assert any(len(valid)==2 for _,valid in folds)

def test_mean_and_median_use_training_fold_only():
    y=np.array([[0]*10+[100],[0]*10+[100],[100]*11],dtype=float)
    median=run_constant_loso(y,["A","B","C"],"median")
    mean=run_constant_loso(y,["A","B","C"],"mean")
    np.testing.assert_allclose(mean.oof[2],[0]*10+[100])
    np.testing.assert_allclose(median.oof[2],[0]*10+[100])
    assert len(mean.scores)==3
    validate_curves(median.oof)

def test_curve_validation_rejects_invalid_labels():
    with pytest.raises(ValueError): validate_curves(np.array([[1,2,3,4,5,6,7,8,9,10,99]]))
    with pytest.raises(ValueError): validate_curves(np.array([[4,3,5,6,7,8,9,10,11,12,100]]))

def test_unknown_method():
    with pytest.raises(ValueError): constant_predictor(np.array([[0]*10+[100.]]),"arbitrary")
