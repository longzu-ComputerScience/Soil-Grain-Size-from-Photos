# Research findings

A condensed record of how the submitted model came about. Failed experiments are listed
too: they explain the design and prevent repeating them. Scores are Kaggle LOSO EMD on
the 24 training soils unless stated; "LB" marks an interval lower bound, not an EMD.

## Path to the submitted model

| Exp. | Idea | Key evidence | Decision |
|---|---|---|---|
| EXP-000 | Training-fold mean curve | LOSO 89.89 | baseline |
| EXP-002 | 15 colour/texture photo statistics, Ridge(α = 10) | LOSO **39.26**; Motorola↔Samsung camera proxy 59.79; Private 56.998 | first submission |
| EXP-003/004/010 | Grayscale, LBP/gradient, physical-scale LoG texture | camera proxy improved (54–46), LOSO did not | inconclusive |
| EXP-005/006/017 | Frozen ResNet18 / DINOv2 global or mean-patch embeddings + Ridge | LOSO 54–67 | rejected |
| EXP-012 | Latent kernel median | LOSO 36.23 but only 5 unique test curves; Public 81.75 | rejected after submission; motivated the collapse audit |
| EXP-021–024 | PSF-harmonised physical-scale grayscale features (+ FRDR) | feature distributions aligned across labs, but FRDR→Kaggle 88.6 (constant curve 89.9) | rejected |
| EXP-025 | **Frozen DINOv2-base tiles at fixed physical scale + gated-attention MIL + 314 FRDR soils** | FRDR→Kaggle 59.95; grayscale beats RGB for transfer (59.95 vs 75.12); attention beats mean pooling (59.95 vs 66.44) | kept for research |
| EXP-026 | Multiscale 2 + 4 px/mm bags (`w1`) | LOSO 41.63, FRDR→Kaggle 57.69; Private 20.179 | submitted |
| EXP-027 | Ablations on a v2 manifest (all dry trays) | see below | B2 staged and submitted |

### EXP-027: the B2 decision

Each change was compared with B0 (the same recipe with 2 + 4 px/mm, all dry trays). The
pre-registered rule required the composite (mean of LOSO and FRDR→Kaggle) to be no more
than 1.0 worse than B0.

| Variant | LOSO | FRDR→Kaggle | Composite | FRDR CV LB (sand-like) | UCL-dev LB | Rule |
|---|---:|---:|---:|---:|---:|---|
| B0 | 43.12 | 59.21 | 51.17 | 19.20 (10.53) | 56.0 (n = 32) | reference |
| B1 + moist bags | 43.34 | 71.50 | 57.42 | 19.51 | 59.0 | rejected |
| **B2 + 10 px/mm** | 44.75 | 63.46 | 54.11 | **16.54 (7.27)** | **29.8** (n = 33) | **rejected by the rule** |
| B3 DINOv2-large | 46.69 | 61.12 | 53.91 | 18.56 | 46.8 | rejected |

B2 failed the rule. Its gains appeared exactly where 10 px/mm content exists: FRDR sands
and the iPhone UCL-dev set. The Kaggle-based composite evaluates B2 on training photos
that mostly have no 10 px/mm tiles. B2 was therefore staged as an alternative and
submitted. It became the best Private score (10.58). That outcome is recorded; the
development decision is not rewritten.

## What did not work afterwards (post-submission research)

| Exp. | Idea | Result |
|---|---|---|
| EXP-028 | Fine-tune DINOv2's last block on FRDR | FRDR CV improved, transfer worse (FRDR→Kaggle 56.4 → 64.6) |
| EXP-029–031 | SAM2 segmentation / photo-sieving with a learned mass mapping | worse than the MIL head on exact FRDR coarse sieves (5.85 vs 3.72 pp) |
| EXP-032 | Separate fine-fraction head (F = P₂·G) | fine-cutoff, sand and UCL gates failed |
| EXP-034 | Scale-equivariant zoom augmentation; SandSnap smartphone sands | SandSnap held-out LB 17.2 → 7.1, but coarse/no-harm gates failed; synthetic zoom gains did not transfer |

## Lessons

* **Validation mismatch.** The 24 training soils are 12 gravels, 11 silts/clays and one sand, while the test photos look mostly like sands and gravels. Neither LOSO nor the ~3-soil Public score ranked the submissions in Private order.
* **Physical scale and resolution matter more than encoder size.** Grayscale, PSF-harmonised tiles at fixed mm scales transferred across labs; colour and larger encoders did not help.
* **Interval labels.** They let an external dataset with different sieves supervise the model without inventing data.
* **Check for collapse.** A valid CSV is not enough: always audit how diverse the test predictions are.
