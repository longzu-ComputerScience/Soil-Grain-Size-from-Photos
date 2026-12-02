# Third-party notices

This repository contains no third-party data or model weights. The code downloads or reads the
following resources at run time; each remains under its own licence.

## Data

* **Kaggle competition data**: *Predicting Soil Grain Size Distributions from Images*. Used under
  the competition rules; obtain it from Kaggle.
* **Photogranulometry v1.0** (FRDR/ÉTS): Plante St-Cyr, T., Duhaime, F., Dubé, J.-S. & Grenier, S. (2025).
  Federated Research Data Repository. https://doi.org/10.20383/103.01316 — CC BY 4.0.
  *Changes made:* metadata converted to lower/upper cumulative-percentage bounds at the
  competition's 11 sieve sizes; photos resampled, masked, normalised and cut into tiles for feature
  extraction (`scripts/build_frdr_bounds.py`, `scripts/kaggle_tilemil/extract_v2_kernel_src.py`).
* **UCL coastal sediment photographs and particle-size data**: Gong & Burningham, Zenodo record 21805039.
  https://zenodo.org/records/21805039 — CC BY 4.0. Used for evaluation only.
  *Changes made:* mass bins converted to cumulative interval bounds; photos processed as above.

## Models

* **DINOv2** (`facebook/dinov2-base`): Meta AI, Apache License 2.0. Oquab, M. et al. (2023).
  *DINOv2: Learning Robust Visual Features without Supervision*. https://arxiv.org/abs/2304.07193

## Software

NumPy, pandas, scikit-learn, Pillow, openpyxl, OpenCV, PyTorch, Hugging Face Transformers, pytest
and the Kaggle API client, each under its own licence.
