# Post-competition retrospective (supplementary)

Written **after** the competition ended (2 Dec 2026). Nothing on this page influenced the
submitted model, which was fixed and uploaded on 10 Nov 2026.

We studied two higher-ranked public solutions as references for future work. Their scores are as
reported by their authors; we did not reproduce them.

* 5th place (author-reported Private 8.63): [Komil-parmar/soil-grain-size-from-photos](https://github.com/Komil-parmar/soil-grain-size-from-photos).
  It measures grains directly with a segmentation model on native-resolution crops and fits a
  censored size distribution, with a smartphone-sand specialist calibrated on SandSnap.
* 8th place (author-reported Private 9.45): [kunaldesale2408/soil-grain-kaggle](https://github.com/kunaldesale2408/soil-grain-kaggle).
  It uses native-resolution morphological granulometry and DINOv2 features with separate sand and
  gravel models, transferred from the same FRDR/ÉTS dataset.

Both write-ups describe steps we deliberately avoid in any future work: labels decoded from the
Public leaderboard, test-specific manual inputs, and leaderboard-conditioned calibration. No code,
predictions or constants from either repository are used or included here.

## Ideas worth testing independently

These overlap with directions our own logs had already pointed to:

* **Native-resolution sand measurement** (13.9–19.5 px/mm instead of 10 px/mm). Our B2 gains also came from higher resolution.
* **Separate sand and gravel experts with a learned router.** Our training set has one sand, so this needs sand-specific external data with source-disjoint validation.
* **Validation that matches the target domain.** Our local LOSO was dominated by silts and clays and did not predict Private performance.

One point that is **not** new for us: our FRDR manifest already used only the first image
(`_01`) of each dry tray (741 photos from 294 soils) before this review.

Any future result must be evaluated independently and clearly marked as post-competition.
