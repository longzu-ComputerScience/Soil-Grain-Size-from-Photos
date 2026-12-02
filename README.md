# Soil Grain Size from Photos (19th place solution of 1,071)

**Multiscale DINOv2 and attention-based multiple-instance learning for soil particle-size distributions**

> **19th of 1,071 ranked teams · Top 1.77% · Private EMD 10.57924**
> 
> Kaggle competition [*Predicting Soil Grain Size Distributions from Images*](https://www.kaggle.com/competitions/soil-grain-size-from-photos) (2026).
> Our EXP-027 B2 model cut the observed Private-leaderboard error by 81.44% relative to our first submission.

The model looks at several smartphone photos of one soil sample and predicts its cumulative particle-size distribution (PSD): the mass percentage finer than 11 sieve sizes from 0.002 mm (clay) to 200 mm (cobbles).

## The problem

* **Prediction unit = one physical soil.** Each soil has 3–8 photos; the target is one curve per soil.
* **Very few labels.** 24 labelled training soils (127 Android photos) and 10 test soils (35 iPhone photos).
* **Domain shift.** The training photos come from Motorola/Samsung phones at about 4.6 px/mm. The test photos come from iPhone 14/16 at 13.9–19.5 px/mm, taken in a different lab.
* **Metric.** Log-weighted Earth Mover's Distance between cumulative curves, averaged over soils (lower is better):

  $$\mathrm{EMD}=\sum_{i=1}^{10}\left|F_i-\hat F_i\right|\,\bigl[\log_{10} d_{i+1}-\log_{10} d_i\bigr]$$

## Results

| Model | Kaggle LOSO EMD (24 soils) | Public EMD | Private EMD |
|---|---:|---:|---:|
| EXP-002 — colour/texture statistics + Ridge | **39.25787** | 53.60119 | 56.99782 |
| EXP-026 — DINOv2 tiles at 2 + 4 px/mm, gated MIL | 41.63219 | 44.76693 | 20.17883 |
| **EXP-027 B2 — DINOv2 tiles at 2 + 4 + 10 px/mm, gated MIL** | 44.75309 | **44.40969** | **10.57924** |

Leave-one-soil-out (LOSO) cross-validation on the 24 training soils, and the Public score (about 3 test soils), ranked these models in the *opposite* order of their eventual Private performance. The final result could not have been predicted from local validation. B2 even **failed** its pre-registered selection gate. Its main local evidence was better behaviour on higher-resolution, independently labelled sources: FRDR sand-like soils and an iPhone sediment set. On that evidence it was staged as an alternative and submitted. See [docs/experiments.md](docs/experiments.md).

All six submissions, their file hashes and verification sources are in [results/submissions.csv](results/submissions.csv) and [results/winning_artifact.json](results/winning_artifact.json). Rank and scores were re-checked through the Kaggle API (paginated private leaderboard, 1,071 rows).

## Method (EXP-027 B2)

```mermaid
flowchart LR
  A["Photos of one soil<br/>(device px/mm prior)"] --> B["Resample to 2 / 4 / 10 px/mm<br/>if native resolution allows"]
  B --> C["Tray/background mask,<br/>common optical blur,<br/>grayscale + illumination normalisation"]
  C --> D["224 px tiles<br/>(112 / 56 / 22.4 mm fields)"]
  D --> E["Frozen DINOv2-base<br/>CLS + mean patch token<br/>(1,536-d) + scale flag"]
  E --> F["One bag per soil<br/>(all photos, all scales)"]
  F --> G["Gated attention pooling"]
  G --> H["Softmax over 11 mass bins<br/>→ cumulative sum"]
  H --> I["Monotone PSD in [0, 100],<br/>200 mm = 100"]
  L["Labels: Kaggle exact curves +<br/>FRDR interval bounds"] -. "interval EMD loss" .-> G
```

1. **Physical scale, not pixels.** Each photo is resampled to fixed physical resolutions using the device pixel density, so a tile always covers the same area in millimetres. A scale is used only when the photo's native resolution supports it (`native ≥ 0.95 × scale`):

   | Scale | Tile field of view | Kaggle train (≈4.6 px/mm) | iPhone test (13.9–19.5) | FRDR (25.4) |
   |---|---|---|---|---|
   | 2 px/mm | 112 mm (gravel, cobbles) | yes | yes | yes |
   | 4 px/mm | 56 mm | yes | yes | yes |
   | 10 px/mm | 22.4 mm (sand grains) | 3 photos only | yes | yes |

2. **Camera harmonisation.** Images are blurred to a common target point-spread function per scale, so sharper phones do not look "finer". Tray rims and LED bars are masked, and only tiles with < 10 % masked pixels are kept. Colour is discarded: grayscale, flat-field and robust contrast normalisation. Colour features had transferred poorly between labs.
3. **Frozen foundation features.** `facebook/dinov2-base` stays frozen. Each tile becomes its last-layer CLS token concatenated with the mean patch token, plus a one-hot scale flag.
4. **Gated-attention MIL.** All tiles of a soil (every photo, every scale) form one bag. A gated attention network (LayerNorm → 256-d → 128-d tanh·sigmoid gate) pools them into a soil embedding.
5. **Structured output.** A linear layer gives 11 mass-bin probabilities. Their cumulative sum is a valid PSD by construction.
6. **External supervision with honest labels.** 294 dry soils (741 photos) from the [FRDR/ÉTS Photogranulometry dataset](https://doi.org/10.20383/103.01316) are added to the 24 Kaggle soils. Most FRDR soils are not measured exactly at the competition's 11 sizes. Instead of interpolating, each label is an **interval** [lower, upper] derived from the sieves that were actually measured. The loss is a log-diameter-weighted, smoothed distance *outside* the interval (zero inside).
7. **Training and inference.** Only the MIL head is trained: 60 epochs, AdamW, OneCycle, 16 soils per batch, 48 random tiles per bag. The test prediction is the mean of three seeds (0, 1, 2) trained on all 24 Kaggle soils plus the dry FRDR soils.

Full specification: [docs/method.md](docs/method.md) · recipe: [configs/exp027_b2.json](configs/exp027_b2.json) (unit-tested against the kernel source).

## Quick start (no competition data needed)

```bash
pip install -r requirements/cpu.txt
python -m pytest -q                              # offline tests (synthetic data)
pip install torch                                # optional, CPU build is enough
python scripts/demo_b2_head_synthetic.py         # runs the historical B2 head on synthetic bags
```

With the official data (after accepting the competition rules on Kaggle):

```bash
python scripts/download_data.py                  # official files -> data/
python scripts/make_submission.py --predictions runs/test_B2_s10.csv \
    --template data/sample_submission.csv --out runs/submission_b2.csv
python scripts/validate_submission.py runs/submission_b2.csv --template data/sample_submission.csv
python scripts/audit_submission_risk.py --template data/sample_submission.csv --candidate runs/submission_b2.csv
```

## Reproducibility

| Level | What it means | Status |
|---|---|---|
| 1. Artifact | Rebuild the exact uploaded B2 CSV from its raw predictions and the official template | **Verified**: byte-identical (`f4d557f7…`) |
| 2. Prediction | Retrain the 3-seed MIL head on the original tile embeddings | Code and recipe published; embeddings must be regenerated (no fitted head checkpoint was kept) |
| 3. End to end | Data → manifest → DINOv2 extraction → training → submission | Manifest and FRDR label bounds rebuild **byte-identically**. GPU stages run as private Kaggle kernels; a fresh end-to-end rerun has not been performed |

Step-by-step instructions, inputs and runtimes: [docs/reproduction.md](docs/reproduction.md).

## Repository layout

```text
configs/        B2 recipe and sealed UCL ID list
docs/           method, reproduction, experiments, data & licences, provenance, retrospective
results/        verified scores, hashes and validation summary (no data)
scripts/        submission formatter/validator/risk audit, data & manifest builders, EXP-002 baseline
scripts/kaggle_tilemil/   historical Kaggle GPU kernel sources + public kernel builder
src/            metric, constraints, data loading, EXP-002 features, B2 head loader
tests/          offline tests (synthetic fixtures only)
```

## Limitations

* **Small, shifted validation.** 24 training soils include only one sand, while the test set is visually dominated by sands and gravels. Local CV was not a reliable guide to the Private score.
* **Nominal scale.** Pixel densities are per device, not calibrated per photo. A ruler check on one test photo agreed within about 5 %.
* **Coarse tail.** Training data contain almost no mass above 63 mm, so cobble-rich soils are under-supported.
* **Environment.** The Kaggle GPU image's package versions and the DINOv2 Hub revision were not pinned during the competition.
* **No fitted checkpoint.** Reproducing predictions requires retraining the small MIL head. The historical B2 run, including all of its validations, took about 10 minutes on one T4.

## Data and licences

No competition data, external images, embeddings or labels are included. The official data must be downloaded from Kaggle under the competition rules. External datasets (FRDR/ÉTS, UCL) are CC BY 4.0 and are cited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Details: [docs/data-and-licenses.md](docs/data-and-licenses.md).

**Code licence:** not yet chosen by the repository owner. Until a `LICENSE` file is added, no reuse rights are granted. See [docs/data-and-licenses.md](docs/data-and-licenses.md) for the recommendation.

## Post-competition note

After the competition we studied two higher-ranked public solutions for future work. They did not influence this submission: [docs/post-competition-retrospective.md](docs/post-competition-retrospective.md).
