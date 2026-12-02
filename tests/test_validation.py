import pytest
from src.validation import assert_group_disjoint

def test_disjoint_groups_pass():
    assert_group_disjoint(["A", "B"], ["C"])

def test_overlap_groups_fail():
    with pytest.raises(AssertionError):
        assert_group_disjoint(["A", "B"], ["B", "C"])
