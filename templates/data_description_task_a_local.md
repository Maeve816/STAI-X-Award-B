# Local Dry-Run Data Description

This file describes a local development dataset used to test the Award B generic pipeline. It is not part of the official Award B evaluation data.

Training target file: `train/dose_sys_train.csv`

Training covariates file: `train/covariates.csv`

Prediction covariates file: `val/covariates.csv`

Sample submission file: `sample_submission.csv`

Target column: `rate_per_10000_ed_visits`

Row ID column: `row_id`

The `submission.csv` file must have columns `row_id`, `rate_per_10000_ed_visits`.

Possible time column: `period_id`

Possible entity column: `jurisdiction`

Possible category column: `overdose_category`

Metric: block-averaged MAE over categories. The minimal dry-run pipeline only needs to generate a valid prediction file.

Local testing warning: the actual Award B pipeline must not require these exact field names or file names.
