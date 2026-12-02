# Data and licences

## What this repository contains

Original source code, configuration, documentation, and aggregate results (scores, hashes and
validation summaries). It contains **no** dataset files, images, labels, embeddings or
predictions.

## Datasets used

| Dataset | Use in B2 | Licence (as declared by the provider) | How to obtain |
|---|---|---|---|
| Kaggle competition data (photos, labels, PPM table, template) | training and test | governed by the competition rules | download from Kaggle after accepting the [rules](https://www.kaggle.com/competitions/soil-grain-size-from-photos/rules) |
| FRDR/ÉTS Photogranulometry v1.0 — Plante St-Cyr, Duhaime, Dubé, Grenier (2025), [doi:10.20383/103.01316](https://doi.org/10.20383/103.01316) | training (interval labels, 294 dry soils) | CC BY 4.0 | metadata files + photos streamed by the kernel ([reproduction.md](reproduction.md)) |
| UCL coastal sediment photos and PSD — Gong & Burningham, [Zenodo 21805039](https://zenodo.org/records/21805039) | evaluation only | CC BY 4.0 | workbook + ZIP members via HTTP Range |

The external-data clause of the competition rules (section 2.6) allowed free, publicly available
external data. Section 3.4.b forbids human-generated labels or predictions for test records; none
were used. Permission to use data during the competition does not establish a right to
redistribute it. That is why no data files are included here.

Models: `facebook/dinov2-base`, Apache-2.0 ([model card](https://huggingface.co/facebook/dinov2-base);
Oquab et al., 2023, [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)). The weights are downloaded at
run time and not redistributed.

Datasets examined only in post-submission research and **not** part of B2: SandSnap
([Zenodo 7063226](https://zenodo.org/records/7063226), CC BY 4.0) and BJTU gradation photos
(research/non-commercial terms). Neither is used by the code in this repository.

## Licence of this repository's code

The owner has **not yet selected a licence**. Without a `LICENSE` file, default copyright applies
and others may not reuse the code.

Recommendation before making the repository public: add **Apache-2.0**. It is permissive, includes
a patent grant, and matches the licence of the DINOv2 dependency. Keep
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) alongside it. Data and model weights stay under
their own licences in every case.
