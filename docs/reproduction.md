# Reproduction guide

Three levels of reproduction, from cheapest to most complete. Each step names the
inputs it needs; none of the inputs are stored in this repository.

| Level | Inputs | Verified on 2026-12-02 |
|---|---|---|
| 1. Artifact | official `sample_submission.csv`, raw B2 predictions `test_B2_s10.csv` | Rebuilt upload is byte-identical (SHA-256 `f4d557f7…`); EXP-026 rebuild also identical |
| 2. Prediction | DINOv2 tile embeddings (`emb_base_s{2,4,10}.npz`, `emb_meta.json`) + label payload | Not rerun. The original embeddings exist only in a private Kaggle kernel output; no fitted head was kept |
| 3. End to end | official data, FRDR metadata, UCL metadata, Kaggle GPU | Manifest and FRDR bounds rebuilt byte-identically; GPU stages not rerun |

## 0. Environment

```bash
pip install -r requirements/cpu.txt            # local steps and tests
pip install -r requirements/data.txt           # optional: download helpers
```

The GPU stages run as **private Kaggle kernels** (one Tesla T4) in the Kaggle Python image.
The competition run did not record that image's package versions or a DINOv2 Hub
revision; see [../requirements/kaggle-gpu.txt](../requirements/kaggle-gpu.txt).

## 1. Official competition data

Accept the rules on the [competition page](https://www.kaggle.com/competitions/soil-grain-size-from-photos/rules),
configure Kaggle authentication, then:

```bash
python scripts/download_data.py                # copies the official files into data/
python scripts/audit_csvs.py                   # structural audit -> runs/artifacts/
```

Expected layout: see [../data/README.md](../data/README.md).

## 2. FRDR/ÉTS Photogranulometry interval labels

Download three small metadata files (≈3 MB) of [doi:10.20383/103.01316](https://doi.org/10.20383/103.01316)
into `data/external/frdr/`:

```text
https://www.frdr-dfdr.ca/repo/files/1/published/publication_1311/submitted_data/metadata/psd_mass_overview_v1_0.xlsx
https://www.frdr-dfdr.ca/repo/files/1/published/publication_1311/submitted_data/metadata/psd_mass_path_80_to_0_0018mm.csv
https://www.frdr-dfdr.ca/repo/files/1/published/publication_1311/submitted_data/metadata/psd_mass_path_80_to_0_08mm_no_ballast.csv
```

```bash
python scripts/build_frdr_bounds.py --meta-dir data/external/frdr --out-dir runs
# -> runs/frdr_cdf_bounds.csv (319 soils; SHA-256 8dc7c557… in the competition run)
```

The full FRDR image corpus is about 441 GB. **Do not download it.** The extraction
kernel streams only the 1,046 photos listed in the manifest and never stores them.

## 3. UCL evaluation inputs (evaluation only)

```bash
python scripts/build_ucl_inputs.py zip-manifest --out runs/ucl_zip_manifest.json   # HTTP Range, ~70 KB
# download https://zenodo.org/records/21805039/files/Gong_DebenData.xlsx to data/external/ucl/
python scripts/build_ucl_inputs.py bins --xlsx data/external/ucl/Gong_DebenData.xlsx --out runs/ucl_bins.json
```

UCL bags are only scored (UCL-dev). They never enter training, so they do not change
the B2 test predictions. The historical training code still evaluates them, which is why
they are part of the manifest.

## 4. Manifest

```bash
python scripts/build_b2_manifest.py --data-dir data --frdr-meta-dir data/external/frdr \
    --frdr-bounds runs/frdr_cdf_bounds.csv --ucl-zip-manifest runs/ucl_zip_manifest.json \
    --ucl-bins runs/ucl_bins.json --ucl-sealed-plan configs/ucl_sealed_ids.json --out runs/meta_v2.json
```

With the same inputs the output equals the competition manifest byte for byte
(SHA-256 `6849bd35ccc98715e570f6d130a5b5a38c413d5cfca6861b2492a52b23c281c8`):
162 Kaggle photos, 1,046 FRDR photos (741 dry from 294 soils, 305 moist), and
39 UCL-dev photos from 35 soils.

## 5. DINOv2 tile extraction (Kaggle GPU)

```bash
python scripts/kaggle_tilemil/build_kernels.py extract2 runs/k_extract2 --owner YOUR_KAGGLE_USERNAME \
    --meta runs/meta_v2.json --base-only
kaggle kernels push -p runs/k_extract2
```

* The kernel needs internet to stream FRDR photos, UCL ZIP members and the
  DINOv2 weights. It mounts the competition data.
* The historical run (both encoders) took 2,209 s. `--base-only` skips the
  DINOv2-large encoder, which B2 does not use.
* Tiles per scale in the historical run: 8,216 (s2), 53,927 (s4), 103,030 (s10).
* Output: `emb_base_s{2,4,10}.npz` (FP16, 1,536 features per tile) and `emb_meta.json`.

## 6. Train the B2 head (Kaggle GPU)

```bash
python scripts/kaggle_tilemil/build_kernels.py train3 runs/k_train3 --owner YOUR_KAGGLE_USERNAME \
    --meta runs/meta_v2.json --bounds runs/frdr_cdf_bounds.csv --b2-only
kaggle kernels push -p runs/k_train3
kaggle kernels output YOUR_KAGGLE_USERNAME/soil-psd-tilemil-exp027 -p runs/
```

* Without `--b2-only` the kernel runs the full EXP-027 sweep (B0, B1, B2, B3 and
  the B4 combination; ≈90 min).
* `--b2-only` removes the other variants by exact text anchors. The B2 code path
  stays byte-for-byte the historical template (checked by
  `tests/test_pipeline_builders.py`).
* Outputs: `test_B2_s10.csv` (raw predictions), `oof_B2_s10.csv` and `exp027_results.json`. The
  JSON holds FRDR 5-fold CV, FRDR→Kaggle, Kaggle LOSO and UCL-dev scores.

## 7. Submission

```bash
python scripts/make_submission.py --predictions runs/test_B2_s10.csv \
    --template data/sample_submission.csv --out runs/submission_b2.csv
python scripts/validate_submission.py runs/submission_b2.csv --template data/sample_submission.csv
python scripts/audit_submission_risk.py --template data/sample_submission.csv --candidate runs/submission_b2.csv
python scripts/verify_artifacts.py --predictions runs/test_B2_s10.csv --template data/sample_submission.csv
```

`verify_artifacts.py` reports **MATCH** only for the original predictions. A rerun will
generally not be byte-identical: GPU kernels are not bit-deterministic, the Kaggle image
and DINOv2 weights are unpinned, and the image order in the embedding files can change.
Compare curves numerically, and scores with `--oof … --labels data/Training_labels_updated.csv`.

## EXP-002 baseline (CPU)

```bash
python scripts/run_baselines.py              # EXP-000/001 constant baselines (needed by the next step)
python scripts/run_image_baseline.py         # EXP-002: LOSO 39.25787 in the competition run
```
