import pandas as pd
import pytest
from src.constants import TARGET_COLUMNS
from src.data import find_data_paths, load_labels, load_test_template

def test_missing_real_data_reported(tmp_path):
    with pytest.raises(FileNotFoundError,match="Missing official Kaggle"):
        find_data_paths(tmp_path)

def test_loader_accepts_2_point_zero_header(tmp_path):
    row={"sample_id":"G190",**dict(zip(TARGET_COLUMNS,range(0,110,10)))}
    row["200"]=100
    row["2.0"]=row.pop("2")
    path=tmp_path/"Training_labels_updated.csv"
    pd.DataFrame([row]).to_csv(path,index=False)
    df=load_labels(path)
    assert "2" in df.columns
    assert df.loc[0,"200"]==100

def test_template_requires_exact_header_order(tmp_path):
    path=tmp_path/"sample_submission.csv"
    pd.DataFrame({"sample_id":["X"],**{col:[0] for col in TARGET_COLUMNS}}).to_csv(path,index=False)
    assert len(load_test_template(path))==1
    bad=tmp_path/"bad.csv"
    pd.DataFrame({"sample_id":["X"],"0.002":[1]}).to_csv(bad,index=False)
    with pytest.raises(ValueError): load_test_template(bad)


def test_template_preserves_exact_kaggle_diameter_spelling(tmp_path):
    path = tmp_path / "sample_submission.csv"
    template = {"sample_id": ["X"], **{col: [0] for col in TARGET_COLUMNS}}
    template["2.0"] = template.pop("2")
    ordered = ["sample_id", *["2.0" if c == "2" else c for c in TARGET_COLUMNS]]
    pd.DataFrame(template)[ordered].to_csv(path, index=False)
    loaded = load_test_template(path)
    assert list(loaded.columns) == ordered
