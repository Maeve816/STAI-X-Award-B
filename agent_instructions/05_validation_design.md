# Stage 05 — Validation Design

## Purpose

Choose a generic, leakage-safe validation plan that matches the inferred data structure.

## Inputs

- Training table.
- Inferred schema.
- Target column.

## Outputs

- `validation_plan.json`.
- `validation_results.csv`.
- `validation_results_summary.json`.
- `validation_metric_diagnostics.json`.
- Fold metadata and validation notes in report context.
- Validation notes in report context.

## Main Code

- `src/validation.py`
- `src/metrics.py`

## Required Behavior

- Detect validation capability before choosing a split.
- If a time column exists and at least 12 periods are present, use `time_multi_origin`.
- If a time column exists with 4-11 periods, use `time_last_block`.
- If no time exists but enough groups exist, use `group_holdout`.
- If no time or group structure exists but enough rows exist, use `random_holdout`.
- If data is too small, skip validation and document the limitation.
- Infer `mae` or `block_mae`; if a block/category metric is described, compute equal-weighted block MAE.
- Treat group/random folds as diagnostic only when time-aware forecasting validation is available.
- When panel target-history features are evaluated, validation rows must use only fold-train target history.
- Fit preprocessing on fold-train rows only.
- Do not compute full-data lag features and then score validation rows.
- Select models using the primary validation metric only.
- Prefer lower-tier/simpler models when validation scores are effectively tied.

## Forbidden Behavior

- Do not leak prediction rows into validation targets.
- Do not use validation target values as lag/history inputs for other validation rows.
- Do not tune directly on hidden labels.
- Do not block output generation because validation is weak.

## Success Criteria

- The report explains selected strategy, folds, metric, block column if any, and limitations.
- `validation_plan.json` records strategy, folds, time/group columns, holdout periods/groups, and warnings.
- `validation_results.csv` records per-model, per-feature-set, per-fold metrics.
- `validation_results_summary.json` records selected strategy, model, score, and tie-breaker status.
- `validation_metric_diagnostics.json` records metric inference and per-block diagnostics when available.
- Panel-history validation diagnostics record `validation_target_used = false`.
- Model selection remains conservative when validation scores are unavailable.

## Fallback

Skip validation and select a safe model/fallback if a reliable split cannot be built.

## Update Notes

When modifying this stage, also update:

- `config/workflow_manifest.json` if artifacts or modules change.
- relevant tests/checkers.
- report context if the output shown in `report.pdf` changes.
