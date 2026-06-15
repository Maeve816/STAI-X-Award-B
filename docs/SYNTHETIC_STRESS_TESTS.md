# Synthetic Stress Tests

## Purpose

The synthetic stress tests check whether the Award B pipeline remains generic when hidden-style data changes column names, target names, period counts, category labels, file names, covariate availability, and description quality.

The tests are not intended to optimize score. They verify automation robustness and output validity.

After Step 7 they also verify leakage-safe panel-history behavior. After Step 8 they verify validation strategy selection, block-aware metrics, and tie-breaking.

## Covered Cases

- `case_00_baseline_task_like_synthetic`: task-like synthetic panel with familiar structural names.
- `case_01_renamed_columns`: all key columns and file names are renamed.
- `case_02_renamed_target_only`: target and row ID are renamed.
- `case_03_changed_period_count`: train and prediction period counts differ from local Task A.
- `case_04_changed_category_names`: category labels are unrelated to the local Task A domain.
- `case_05_missing_covariates`: train and prediction covariates differ and contain missing values.
- `case_06_no_category_column`: category is absent.
- `case_07_no_time_column_tabular`: plain tabular regression fallback.
- `case_08_partial_description`: description omits some schema details.
- `case_09_vague_or_misleading_description`: target is inferred from sample submission structure.
- `case_10_missing_optional_text_column`: text-like covariate appears on only one side.
- `case_11_panel_lag_signal`: panel target depends on previous target history.
- `case_12_panel_lag_no_leakage_block`: validation block checks that validation targets are not used as lag inputs.
- `case_13_unseen_future_periods`: future time values are unseen in training.
- `case_14_no_panel_history_possible`: panel history is disabled gracefully for plain tabular data.
- `case_15_unseen_entity_in_prediction`: prediction contains an entity with no training history.
- `case_16_validation_time_multi_origin`: enough periods trigger multi-origin time validation.
- `case_17_validation_time_last_block_few_periods`: few periods trigger last-block time validation.
- `case_18_validation_group_holdout_no_time`: grouped data without time triggers group holdout.
- `case_19_validation_random_holdout_tabular`: plain tabular data triggers random holdout.
- `case_20_block_metric_category_average`: block-averaged MAE is inferred and checked.
- `case_21_validation_tie_breaker`: near-tied validation scores prefer simpler models.

## How to Run

From repository root:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_synthetic_stress_tests.py --generate --quick
```

Optional generator-only command:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\generate_synthetic_stress_datasets.py --output-dir award_b_workspace\stress_tests\generated --seed 42
```

## Outputs

Per-case outputs are written to:

```text
award_b_workspace/stress_tests/outputs/<case_id>/
```

Aggregate reports are written to:

```text
award_b_workspace/stress_tests/reports/synthetic_stress_test_results.csv
award_b_workspace/stress_tests/reports/synthetic_stress_test_results.json
award_b_workspace/stress_tests/reports/synthetic_stress_test_summary.md
```

## Interpreting Results

- `pass`: required outputs exist, submission schema is valid, inferred schema matches expectations, and predictions are finite.
- Panel-history cases also require safety diagnostics with `validation_target_used = false`.
- Validation cases also require the expected validation strategy, metric, primary fold count, and report section.
- `warning`: reserved for non-blocking issues in future versions.
- `fail`: a required output, schema, or submission validity check failed.

Warnings from the pipeline are recorded, but warnings alone are not failures if outputs remain valid.

## Limitations

These datasets are synthetic and small. They do not prove final hidden performance, but they help catch brittle assumptions before the official Award B evaluation.
