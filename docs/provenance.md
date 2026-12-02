# Result provenance

## Verification (2026-12-02)

* **Scores** come from the Kaggle submissions API for the team account: six completed submissions.
* **Rank** comes from the paginated private-leaderboard API: 1,071 ranked rows, with this team at row 19 and Private 10.57924.
  The competition metadata reports a separate team count of 1,070, so the rank is stated as
  "19th of 1,071 ranked entries" (19 / 1,071 = 1.77 %).
* **Upload bytes:** the SHA-256 of each uploaded CSV body matched the archived local files.
* **Reconstruction:** `scripts/make_submission.py` rebuilds the B2 upload byte-for-byte from the
  archived raw predictions (`test_B2_s10.csv`, SHA-256 `5f98b3e9…607136d`) and the official template.
  The same holds for EXP-026. The CSVs are written with CRLF line endings, as pandas did on
  Windows during the competition.
* **LOSO recomputation:** recomputing from the archived out-of-fold predictions gives 44.75309 (B2) and 41.63219 (EXP-026).

## The `submission_final.csv` name

The file uploaded on 10 Nov 2026 under the name `submission_final.csv` contained the
**EXP-002 fallback** (Public 53.60119, Private 56.99782). A local file with the same name
was later overwritten with the EXP-026 candidate. Use
[`results/submissions.csv`](../results/submissions.csv), which identifies every upload by
hash, never by file name.

## Pipeline identities

| Item | SHA-256 |
|---|---|
| B2 upload `submission_candidate_EXP027_B2_s10.csv` | `f4d557f75426c5555e1eb6cf582f87103a5fdc08bca27af26c23a781d3715efa` |
| B2 raw predictions `test_B2_s10.csv` | `5f98b3e9d98df0d7434ea691e3a55db7b20eea553508fca97e61258a9607136d` |
| B2 out-of-fold predictions `oof_B2_s10.csv` | `ae9017b63dd5d41501eed61b6e92d03c83c53493cac25047cd4946c31516f5d9` |
| Manifest `meta_v2.json` | `6849bd35ccc98715e570f6d130a5b5a38c413d5cfca6861b2492a52b23c281c8` |
| FRDR interval bounds `frdr_cdf_bounds.csv` | `8dc7c557d934da30ae52d965defa0fe7b4f589b674ff694a6fbea5cd727e5250` |

The kernel templates in `scripts/kaggle_tilemil/` are the files used to build the competition
kernels, without modification. Their bodies (without the embedded payload) matched the source
of the executed private Kaggle kernels. Comments in them refer to
internal experiment documents; their content is summarised in [experiments.md](experiments.md).

The historical builder embedded a gzip timestamp, so its `kernel.py` bytes changed with every
build. The public builder sets that timestamp to zero. Decoded payloads and template bodies are
identical to the historical builder's.

## Deliberately not published

Competition photos, labels and the test-ID template; FRDR/UCL images; the manifest (it lists
competition file names and test IDs); embeddings; out-of-fold and test predictions; the
uploaded CSVs; private kernel outputs and logs. All of these are preserved in the authors'
private research archive together with the full experiment log.
