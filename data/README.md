# data/

Nothing in this folder is committed except this file. `scripts/download_data.py` fills it with the
official competition files once you have accepted the rules on Kaggle:

```text
data/
  Training_labels_updated.csv        24 soils x 11 cumulative percentages
  ppm_updated.csv                    device pixel densities
  sample_submission.csv              10 test soil IDs (template)
  Training-All_Photos_updated/...    127 photos
  Test_All_Photos/...                35 photos
  external/frdr/                     FRDR metadata (see docs/reproduction.md)
  external/ucl/Gong_DebenData.xlsx   UCL workbook (evaluation only)
```

`src/data.find_data_paths` searches this folder recursively and handles the official nested
`name/name` photo folders.
