# Method: EXP-027 B2

Executable sources: [`extract_v2_kernel_src.py`](../scripts/kaggle_tilemil/extract_v2_kernel_src.py)
(tiles and embeddings) and [`train3_kernel_src.py`](../scripts/kaggle_tilemil/train3_kernel_src.py)
(MIL head; variant `B2_s10`). This page describes what that code does.

## 1. Task and target

* One prediction per physical soil (`sample_id`). Photos of the same soil never cross a validation split.
* Target: cumulative mass percentage passing at 0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63 and 200 mm.
  Curves must be non-decreasing, lie in [0, 100], and end at 100 (200 mm).
* Metric ([`src/metrics.py`](../src/metrics.py)): per soil, sum of `|F_i − F̂_i| · (log10 d_{i+1} − log10 d_i)`
  over the first ten cutoffs; then the mean over soils.

## 2. Inputs

| Source | Soils | Photos | Labels | Role in B2 |
|---|---|---|---|---|
| Kaggle train (Motorola Edge, Samsung A52, Motorola Edge 60 Fusion) | 24 | 127 | exact at the 11 cutoffs | training |
| Kaggle test (iPhone 14 / iPhone 16) | 10 | 35 | — | prediction |
| FRDR/ÉTS Photogranulometry, dry photos (Canon EOS R5, 39.4 µm/px) | 294 | 741 (first image `_01` of up to 4 trays per soil) | interval bounds | training |
| FRDR moist photos | (314 identities) | 305 | interval bounds | not used by B2 (ablation B1) |
| UCL coastal sediment, iPhone 14 Pro (golf-ball scale) | 35 (33 with valid tiles) | 39 | interval bounds; exact at 0.063 and 2 mm | evaluation only |

Device pixel densities come from the competition's `ppm_updated.csv`, corrected for image resizing
(Android train ≈ 4.55–4.60 px/mm; iPhone 13.94 and 19.53 px/mm). They are per-device values,
not per-photo calibrations.

## 3. Tiles at physical scales

For each scale s ∈ {2, 4, 10} px/mm, with target optical blur (PSF) 0.70 / 0.35 / 0.14 mm:

1. **Eligibility.** The scale is used only if `native_ppm ≥ 0.95·s`. Most Kaggle training photos therefore get s2 and s4 only. The three Motorola Edge 60 Fusion photos (12.465 px/mm), all test photos and all FRDR photos also get s10. Whether s10 tiles survive masking is decided per photo.
2. **Resample** with area interpolation to s px/mm.
3. **Mask.** Tray-coloured regions are masked when they connect to the image border: blue or black trays, white LED bars, and the white FRDR trays. The mask is grown by 3 mm, and a 4 % frame margin is always masked. Bright or dark stones inside the soil are kept. UCL photos use a white-tray-and-golf-ball mask.
4. **Harmonise.**
   - Add Gaussian blur σ = √(PSF² − PSF_source²) · s, with source PSF 0.22 mm for Android, 0.09 mm for iPhone and UCL, and 0.06 mm for FRDR (at least 0.5 / native px/mm).
   - Convert to grayscale and divide by a masked Gaussian local mean (σ 12.5 mm, computed at 1 px/mm).
   - Normalise by median/MAD, clip to ±3.2, and map to uint8 as 128 + 40·z, replicated to three channels.
5. **Tile.**
   - 224 × 224 px tiles; strides 112 / 112 / 224 px; keep tiles with < 10 % masked pixels.
   - Fields of view: 112 / 56 / 22.4 mm.
   - At most 64 / 96 / 96 tiles per photo. Larger sets are subsampled with a seed derived from `sha256(photo_name:scale)`, so selection is deterministic.

## 4. Frozen encoder

`facebook/dinov2-base` (Hugging Face `AutoModel`, FP16, inference mode, default revision at run
time). Input uses ImageNet mean and standard deviation. Each tile gives the last-layer CLS token concatenated with the
mean of the patch tokens: 1,536 values, stored as FP16. The head appends a 3-value one-hot
scale flag, giving 1,539 inputs per tile.

## 5. Bags and head

* **One bag per soil:** all tiles of all its photos at all available scales. FRDR dry and moist
  photos form separate bag types; B2 uses dry bags only.
* **Head** (`MIL` in the template):
  - LayerNorm → Linear(1539→256) → GELU → Dropout(0.25);
  - gated attention a = w·(tanh(V h) ⊙ sigmoid(U h)) with 128 hidden units, softmax over the tiles of the bag (padding masked);
  - attention-weighted mean → Linear(256→11) → softmax → cumulative sum.

  The output is a monotone CDF in [0, 1] whose last value is 1.
* **Loss** (`loss_fn`): d = relu(lo − F) + relu(F − hi), smoothed as √(d² + ε²) − ε with ε = 0.005. It is weighted by the log10 width of each cutoff interval (the 200 mm cutoff has weight 0) and averaged over soils with equal weights. Exact labels have lo = hi; FRDR labels use their measured intervals.

## 6. FRDR interval labels

[`scripts/build_frdr_bounds.py`](../scripts/build_frdr_bounds.py) reads the measured sieve and hydrometer
values of each soil (the "knots"). At each competition cutoff c:
* lower bound = value at the largest measured size ≤ c (0 if none);
* upper bound = value at the smallest measured size ≥ c (100 if none).

There is no interpolation and no midpoint: unmeasured fractions stay open. 0.63, 2 and 20 mm are
measured exactly for almost all soils; the fine cutoffs are intervals unless the soil had a
hydrometer test. 319 soils have valid curves; 0238 (non-monotone) and 0239 (no PSD) are excluded.

## 7. Training and prediction

* **Optimisation:** AdamW (lr 1e-3, weight decay 1e-2), OneCycleLR, 60 epochs, 16 soils per batch, 48 random tiles per bag per step.
* **Evaluation:** up to 384 evenly spaced tiles per bag.
* **Seeds:** 0, 1, 2; the prediction is the mean of the three seeds' CDFs.
* **Final model:** fit on all 24 Kaggle soils plus the 294 dry FRDR soils.
* **Submission:** [`scripts/make_submission.py`](../scripts/make_submission.py) aligns IDs to the official template (with the historical ü/comma normalisation), clips and makes curves monotone, sets 200 mm to 100, and validates.

## 8. Validation protocols (all computed in the same kernel run)

| Protocol | Definition | B2 value | Type |
|---|---|---:|---|
| Kaggle LOSO | 24 folds; each fold trains on 23 Kaggle soils + all dry FRDR soils | 44.75309 | exact EMD |
| FRDR → Kaggle | train on dry FRDR only, predict the 24 Kaggle soils | 63.46492 | exact EMD |
| FRDR CV | 5 folds ordered by `sha256("20261110:" + id)`; trained on the other FRDR folds only | 16.54413 | interval lower bound |
| UCL-dev | full model, 33 iPhone sediment soils | 29.84563 | interval lower bound |
| Camera proxy | Motorola ↔ Samsung on 21 paired soils (later matched control, EXP-032) | 44.462 | exact EMD |

Lower bounds are not EMD values: they count only the error that is certain given the label intervals.

## 9. How B2 differs from EXP-026

EXP-026 (`multiscale_s2s4_attn_w1`) used an earlier manifest (v1: 1–2 trays per soil, 480 FRDR
photos) and only the 2 and 4 px/mm scales. B2 used the v2 manifest (all dry trays) and added
10 px/mm. The two differ in both data and scale, so their leaderboard difference is not a
clean ablation of the 10 px/mm scale.
