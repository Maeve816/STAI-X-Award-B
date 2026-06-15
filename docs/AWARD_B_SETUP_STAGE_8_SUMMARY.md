# Award B Setup Stage 8 Summary

## Implemented

Step 8 adds a stronger generic validation framework while keeping the Award B pipeline CPU-friendly and domain-neutral.

Key changes:

- validation strategy registry in `src/validation.py`;
- block-aware metric helpers in `src/metrics.py`;
- fold-safe validation feature construction in `src/features.py`;
- validation-aware model selection and tie-breaking in `src/models.py`;
- CLI controls for validation strategy, folds, holdout fraction, diagnostic folds, and metric;
- report updates for validation strategy, metrics, folds, leakage-safety policy, and selected score;
- synthetic validation stress cases `case_16` through `case_21`;
- new validation tests under `tests/`.

## Validation Strategies

Automatic strategy selection now uses:

- `time_multi_origin` for datasets with at least 12 usable time periods;
- `time_last_block` for datasets with 4-11 time periods;
- `group_holdout` for grouped data without time;
- `random_holdout` for plain tabular regression;
- `none` for data that is too small or too ambiguous.

When time-aware validation is available, group and random folds are diagnostic only and do not drive model selection.

## Metrics

The default primary metric is MAE. If `DATA_DESCRIPTION.md` indicates block-averaged MAE or equal category contribution, the pipeline uses equal-weighted `block_mae` and records per-block diagnostics.

## Local Task A Dry-Run

Command used:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_award_b.py --data-dir award_a_workspace\data\input\staix-challenge --description award_b_workspace\templates\data_description_task_a_local.md --output-dir award_b_workspace\reports\local_task_a_dry_run --quick --model-mode quick --enable-panel-history --validation-strategy auto --max-validation-folds 5 --invoke-chatgpt-subagent-test
```

Result:

- status: pass;
- validation strategy: `time_multi_origin`;
- primary folds: 4;
- diagnostic folds: 2;
- selected metric: `block_mae`;
- selected feature set: `basic_plus_panel_history`;
- selected model: `extratrees_small`;
- selected validation score: 1.030800936860611;
- submission validation: pass;
- report quality: pass;
- simulated reviewer: pass.

Fallback sanity run with `--validation-strategy none` also passed and wrote valid local outputs.

## Synthetic Stress Results

The synthetic stress suite now has 22 cases.

Result:

- passed: 22;
- warnings: 0;
- failed: 0.

New Step 8 cases:

- `case_16_validation_time_multi_origin`: pass;
- `case_17_validation_time_last_block_few_periods`: pass;
- `case_18_validation_group_holdout_no_time`: pass;
- `case_19_validation_random_holdout_tabular`: pass;
- `case_20_block_metric_category_average`: pass;
- `case_21_validation_tie_breaker`: pass.

## Other Validation

- workflow checker: pass;
- official-style synthetic demo: pass;
- pytest: 26 passed, 2 expected sklearn warnings about all-missing synthetic lag columns;
- actual repo-root `submission.csv`: not created;
- actual repo-root `report.pdf`: not created;
- `award_b_workspace/data/`: clean except `.gitkeep`.

## Artifacts

Each run now writes:

- `validation_plan.json`;
- `validation_results.csv`;
- `validation_results_summary.json`;
- `validation_metric_diagnostics.json`;
- `model_diagnostics.csv`;
- `model_selection.json`;
- `report_context.json`;
- `report.md`;
- `report.pdf`.

## Known Limitations

- Validation may not exactly match the hidden evaluation split.
- Time folds are simple rolling-origin or last-block folds, not full recursive forecast validation.
- Panel-history prediction remains non-recursive.
- Diagnostic group/random folds are useful warnings but are not used to override time-primary model selection.
- The model zoo remains intentionally modest and CPU-only.

## Next Steps

- Add richer report summaries for validation fold comparisons.
- Consider leakage-safe recursive panel forecasting only if it can be audited clearly.
- Add more synthetic domains with mixed file layouts and noisier descriptions.
