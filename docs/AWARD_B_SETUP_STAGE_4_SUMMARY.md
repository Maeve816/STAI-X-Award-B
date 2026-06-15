# Award B Setup Stage 4 Summary

## Scope

Stage 4 adds synthetic hidden-dataset stress tests for the Award B pipeline. The goal is robustness, not leaderboard optimization.

The stress tests verify that the pipeline still writes valid outputs when column names, target names, periods, categories, file names, covariate availability, and `DATA_DESCRIPTION.md` quality vary.

## Generated Cases

Eleven synthetic cases were generated:

| Case | Purpose | Status |
|---|---|---|
| `case_00_baseline_task_like_synthetic` | Baseline task-like synthetic panel | pass |
| `case_01_renamed_columns` | Renamed row ID, target, time, entity, category, and files | pass |
| `case_02_renamed_target_only` | Renamed target and row ID | pass |
| `case_03_changed_period_count` | 27 train periods and 9 prediction periods | pass |
| `case_04_changed_category_names` | Non-Task-A category labels | pass |
| `case_05_missing_covariates` | Train/prediction covariate mismatch and missing values | pass |
| `case_06_no_category_column` | Category column absent | pass |
| `case_07_no_time_column_tabular` | Plain tabular fallback without time | pass |
| `case_08_partial_description` | Description omits entity/category/metric details | pass |
| `case_09_vague_or_misleading_description` | Target inferred from sample submission structure | pass |
| `case_10_missing_optional_text_column` | Text column appears only on one side | pass |

## Result Summary

- Cases generated: 11
- Passed: 11
- Warning status: 0
- Failed: 0
- Task A hardcoding scan: pass
- Local Task A dry-run after fixes: pass

`case_08_partial_description` produced one non-fatal pipeline warning because the description mentions hidden target labels. The case still passed all output and schema checks.

## Schema Inference Results

| Case | Row ID | Target | Time | Entity | Category |
|---|---|---|---|---|---|
| `case_00_baseline_task_like_synthetic` | `row_id` | `rate_per_10000_ed_visits` | `period_id` | `jurisdiction` | `overdose_category` |
| `case_01_renamed_columns` | `case_id` | `incident_rate` | `month_code` | `region_code` | `event_type` |
| `case_02_renamed_target_only` | `case_id` | `risk_score` | `period_label` | `site_id` | `category_name` |
| `case_03_changed_period_count` | `forecast_id` | `outcome_value` | `time_bucket` | `unit_code` | `event_class` |
| `case_04_changed_category_names` | `row_id` | `severity_index` | `month_key` | `region_name` | `condition_type` |
| `case_05_missing_covariates` | `record_id` | `service_rate` | `period_code` | `location_code` | `service_type` |
| `case_06_no_category_column` | `row_id` | `demand_level` | `cycle_id` | `facility_id` | none |
| `case_07_no_time_column_tabular` | `sample_key` | `response_value` | none | none | none |
| `case_08_partial_description` | `forecast_row` | `target_level` | `date_code` | `area_id` | `case_type` |
| `case_09_vague_or_misleading_description` | `ticket_id` | `future_load` | `window_label` | `service_area` | `work_kind` |
| `case_10_missing_optional_text_column` | `row_key` | `volume_index` | `report_month` | `branch_id` | `activity_type` |

## Fixes Made

Generic parser and inference improvements:

- Improved parsing of submission-column lists such as `Submission columns are: ...`.
- Added labeled time/entity/category extraction from lines like `Time column: ...`.
- Added broader generic structural hints such as `facility`, `area`, `branch`, `service`, `cycle`, `window`, `kind`, and `activity`.
- Improved target inference from sample submission when the description is vague and the target is the final numeric placeholder column.
- Avoided treating broad words like `label` as target substrings when they are part of a time-like key.
- Added `future` and `holdout` file-name tokens for prediction table discovery.
- Prevented target and category columns from being promoted to entity columns.

Stress-test tooling:

- Added `src/synthetic_data.py`.
- Added `scripts/generate_synthetic_stress_datasets.py`.
- Added `scripts/run_synthetic_stress_tests.py`.
- Added synthetic generation and stress runner smoke tests.
- Added aggregate CSV, JSON, and markdown stress reports.

## Current Robustness Status

The pipeline now handles:

- renamed columns;
- renamed targets;
- changed period counts;
- changed category labels;
- missing and extra covariates across train/prediction;
- absent category columns;
- plain tabular no-time fallback;
- partial descriptions;
- vague descriptions where the sample submission identifies the target;
- optional text column mismatch.

## Report Paths

- `award_b_workspace/stress_tests/reports/synthetic_stress_test_results.csv`
- `award_b_workspace/stress_tests/reports/synthetic_stress_test_results.json`
- `award_b_workspace/stress_tests/reports/synthetic_stress_test_summary.md`

## Clean Workspace Checks

- Synthetic datasets were generated under `award_b_workspace/stress_tests/generated/`.
- Per-case outputs were generated under `award_b_workspace/stress_tests/outputs/`.
- `award_b_workspace/data/` remained empty except `.gitkeep`.
- No root `submission.csv` or `report.pdf` was written.
- No Award A files or submissions were modified.

## Next Recommended Steps

- Add stronger generic validation logic.
- Add leakage-safe generic panel lag features.
- Improve report detail and PDF formatting.
- Add more synthetic cases for shuffled columns, unseen entities, root-level CSV layouts, and Parquet when needed.
- Add modest CPU-friendly models only after validation is more robust.

## Step 5 Report Generator Note

Step 5 has now upgraded report generation and integrated report quality checks into the synthetic stress runner. Each stress case now validates `report.pdf`, `report.md`, `report_context.json`, required markdown sections, and minimum PDF size.
