import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
from PIL import Image
from src.audit import audit_dataset, _matches
from src.constants import TARGET_COLUMNS
ROOT = Path(__file__).resolve().parents[1]

def build_fixture(folder):
    (folder / 'Training-All_Photos_updated').mkdir()
    (folder / 'Test_All_Photos').mkdir()
    rows = []
    for sample, value in [('A', 0), ('B', 20), ('C', 50)]:
        curve = [value] * 10 + [100]
        rows.append({'sample_id': sample, **dict(zip(TARGET_COLUMNS, curve))})
        Image.new('RGB', (20, 20), color='tan').save(folder / 'Training-All_Photos_updated' / f'Motorola_{sample} (1).JPG')
    pd.DataFrame(rows).to_csv(folder / 'Training_labels_updated.csv', index=False)
    pd.DataFrame([{'camera': 'Motorola', 'PPM': 5}]).to_csv(folder / 'ppm_updated.csv', index=False)
    pd.DataFrame([{'sample_id': 'Test-1', **{col: 100 for col in TARGET_COLUMNS}}]).to_csv(folder / 'sample_submission.csv', index=False)
    Image.new('RGB', (20, 20), color='tan').save(folder / 'Test_All_Photos' / 'iPhone_Test-1 (1).JPG')

def test_audit_and_loso_end_to_end(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    build_fixture(data)
    audit = audit_dataset(data)
    assert audit['status'] == 'STRUCTURAL_PASS', audit['errors']
    result = subprocess.run([
        sys.executable, str(ROOT / 'scripts' / 'run_baselines.py'),
        '--data-dir', str(data),
        '--artifacts-dir', str(tmp_path / 'artifacts'),
        '--log', str(tmp_path / 'results.csv')
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    summary = json.loads((tmp_path / 'artifacts' / 'baseline_summary.json').read_text())
    assert summary['n_samples'] == 3
    assert len(summary['results']) == 2
    assert (tmp_path / 'artifacts' / 'oof_median.csv').exists()
    assert (tmp_path / 'results.csv').exists()


def test_german_umlaut_and_decimal_filename_match():
    sample = "HPC_Muenster_BS6_9_0-10m"
    assert _matches("iPhone14_HPC_Münster_BS6_9,0-10m (1)", [sample]) == [sample]


def test_official_nested_photo_folders(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    build_fixture(data)
    for name in ("Training-All_Photos_updated", "Test_All_Photos"):
        wrapper = data / name
        inner = wrapper / name
        inner.mkdir()
        for image in wrapper.glob("*.JPG"):
            image.rename(inner / image.name)
    assert audit_dataset(data)["status"] == "STRUCTURAL_PASS"


def test_audit_flags_unknown_photo(tmp_path):
    data=tmp_path / 'data'
    data.mkdir()
    build_fixture(data)
    Image.new('RGB', (20,20)).save(data / 'Training-All_Photos_updated' / 'Unknown.jpg')
    audit=audit_dataset(data)
    assert audit['status']=='FAILED'
    assert any('Unknown.jpg' in msg for msg in audit['errors'])
