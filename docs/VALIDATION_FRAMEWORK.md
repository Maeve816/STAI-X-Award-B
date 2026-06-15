# Validation Framework

## Purpose

Step 8 makes validation more reliable while staying generic, CPU-friendly, and leakage-safe. The pipeline now chooses validation from the inferred data structure instead of using one fixed split for every hidden dataset.

## Strategy Selection

`src/validation.py` detects validation capability from the training table and schema:

- `time_multi_origin` is selected when a usable time column has at least 12 unique time values.
- `time_last_block` is selected when a usable time column has 4-11 unique time values.
- `group_holdout` is selected when no time column is available but enough entity/category groups exist.
- `random_holdout` is selected for plain tabular regression with enough rows.
- `none` is selected when the data is too small or too ambiguous.

When time-aware validation is available, group and random folds are diagnostic only. They are reported but do not control model selection.

If a very small `--time-budget-min` is supplied, the orchestrator reduces validation folds and disables diagnostic folds so submission and report generation still have time to complete.

## Fold Safety

For every validation fold:

- preprocessing is fit on fold-train rows only;
- fold-valid rows are transformed with fold-train-fitted preprocessing;
- panel-history features for fold-valid rows use only fold-train target history;
- validation targets are never used to construct validation lag features;
- prediction rows use training target history only.

The validation artifacts record leakage-safety status for each fold and feature set.

## Metrics

`src/metrics.py` provides:

- regular MAE;
- equal-weighted block MAE;
- metric inference from `DATA_DESCRIPTION.md` and inferred category/block columns.

If the description explicitly mentions block-averaged MAE or equal category contribution, `block_mae` becomes the primary metric and the inferred category/block column is used for per-block diagnostics. Otherwise MAE remains primary, with block MAE reported diagnostically when a category column exists.

## Model Selection

The model zoo records per-fold metrics for every model and feature set. The final model is selected by the primary validation metric across primary folds only. If scores are effectively tied, the pipeline prefers lower-tier and simpler models. If validation is unavailable, the pipeline falls back to conservative baseline or fast-model ensemble logic.

## Artifacts

Each run writes:

- `validation_plan.json`
- `validation_results.csv`
- `validation_results_summary.json`
- `validation_metric_diagnostics.json`

These files feed `report_context.json` and the generated report.

## Limitations

The validation framework is still intentionally modest. It does not implement recursive forecast validation, large hyperparameter search, or domain-specific scoring assumptions. Time folds may not perfectly match a hidden evaluation split, but they are safer than random folds for forecasting-style data.
