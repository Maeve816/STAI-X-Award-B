# Award B Setup Stage 7 Summary

Note: this file records the Stage 7 result at the time panel-history features were introduced. Stage 8 supersedes the validation details with the stronger framework summarized in `AWARD_B_SETUP_STAGE_8_SUMMARY.md`.

## Scope

Step 7 adds leakage-safe generic panel target-history features and a modest CPU-friendly model zoo expansion with explicit priority tiers.

No Award A code, notebooks, submissions, or data files were modified. No heavy dependencies were added.

## Implemented

- Added `src/panel_history.py`.
- Added panel capability detection.
- Added training lag features that use prior target rows only.
- Added prediction history features that use training target history only.
- Added fold-safe validation history features that do not use validation targets.
- Added panel-history safety audit diagnostics.
- Added `build_features(...)` with basic and `basic_plus_panel_history` feature sets.
- Added `validation_plan.json`, `feature_diagnostics.json`, `panel_history_diagnostics.json`, and `model_selection.json`.
- Added model registry modes: `minimal`, `quick`, and `full`.
- Added priority tiers for fallback, fast default, and optional CPU models.
- Added time budget support through `TimeBudget`.

## Model Zoo

Tier 0:

- global mean;
- group mean;
- recent history mean when panel history exists;
- latest observed value when panel history exists.

Tier 1:

- Ridge;
- small ElasticNet;
- small Lasso;
- HuberRegressor when stable;
- small ExtraTrees.

Tier 2:

- small random forest;
- small gradient boosting;
- small HistGradientBoosting;
- small k-neighbors for small datasets.

No neural networks, GPU-only models, LightGBM, XGBoost, CatBoost, or AutoML dependencies were added.

## Local Task A Dry-Run Results

Panel history enabled:

- status: pass;
- time column: `period_id`;
- group columns: `jurisdiction`, `overdose_category`;
- panel history features: 23;
- safety status: pass;
- selected model: `validation_top_ensemble`;
- selected feature set: `mixed`;
- validation strategy: `time_holdout`;
- submission validation: pass.

Panel history disabled:

- status: pass;
- selected model: `validation_top_ensemble`;
- selected feature set: `basic`;
- validation strategy: `time_holdout`;
- submission validation: pass.

The local Task A dry-runs are development checks only. Award B source remains generic.

## Synthetic Stress Results

Synthetic stress tests now cover 16 cases. Current result:

- passed: 16;
- warnings: 0;
- failed: 0;
- report quality: 16 / 16 pass.

New Step 7 cases:

- `case_11_panel_lag_signal`: pass, panel history enabled, safety pass.
- `case_12_panel_lag_no_leakage_block`: pass, validation target usage false.
- `case_13_unseen_future_periods`: pass, future periods handled with training history only.
- `case_14_no_panel_history_possible`: pass, panel history disabled gracefully.
- `case_15_unseen_entity_in_prediction`: pass, missing group history handled safely.

## Validation Results

Commands run:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\check_agent_workflow.py
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\print_workflow_summary.py
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_award_b.py --data-dir award_a_workspace\data\input\staix-challenge --description award_b_workspace\templates\data_description_task_a_local.md --output-dir award_b_workspace\reports\local_task_a_dry_run --quick --model-mode quick --enable-panel-history --invoke-chatgpt-subagent-test
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_award_b.py --data-dir award_a_workspace\data\input\staix-challenge --description award_b_workspace\templates\data_description_task_a_local.md --output-dir award_b_workspace\reports\local_task_a_dry_run_no_panel_history --quick --model-mode quick --disable-panel-history
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_synthetic_stress_tests.py --generate --quick
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_official_style_synthetic_demo.py
.\.venvs\award_b_minimal\Scripts\python.exe -m pytest award_b_workspace\tests
```

Results:

- workflow checker: pass;
- workflow summary printer: pass;
- official-style synthetic demo: pass;
- pytest suite: 16 passed;
- actual repo-root `submission.csv` and `report.pdf`: not created during local tests;
- `award_b_workspace/data/`: remains clean except `.gitkeep`.

## Known Limitations

- Panel history is non-recursive; predicted values are not used as future lags.
- Time-aware validation is still simple compared with full rolling-origin validation.
- Tier 2 models are intentionally modest and may be skipped under time or data-size constraints.
- Panel-history features depend on inferred time/group columns, so very ambiguous hidden schemas may fall back to basic features.

## Next Steps

- Step 8 now improves generic time-aware validation with multi-origin, last-block, group-holdout, random-holdout, and block-aware metric support.
- Add better report summaries for feature-set comparisons.
- Add more synthetic domains with mixed table layouts.
- Consider leakage-safe recursive panel prediction only if it can be audited clearly.
