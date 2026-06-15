# Stage 06 — Feature Engineering

## Purpose

Build safe, generic features that work across hidden datasets without domain-specific assumptions.

## Inputs

- Training table.
- Prediction table aligned to sample submission.
- Inferred schema.

## Outputs

- `X_train`, `y_train`, `X_pred`.
- Feature names and preprocessing notes for the report.
- `feature_diagnostics.json`.
- `panel_history_diagnostics.json` when panel history is attempted.

## Main Code

- `src/features.py`
- `src/panel_history.py`

## Required Behavior

- Use numeric columns as numeric features.
- Impute missing numeric values.
- Encode categorical columns with unknown-category handling.
- Use only text length, word count, and empty/missing indicators for text-like columns.
- Add simple time-derived features when a time column is available.
- Align train and prediction features by using shared safe columns and derived features.
- When a time column, target column, and entity/category grouping columns are inferred, build leakage-safe panel target-history features.
- Training history features may use only previous target rows within the same group.
- Validation rows may use only fold-train target history.
- For each validation fold, fit imputers and encoders on fold-train rows only, then transform fold-valid rows.
- Prediction rows may use only training target history.
- If panel history fails or is unsafe, fall back to the basic feature set.

## Forbidden Behavior

- Do not use semantic text embeddings in this stage.
- Do not load image or path content.
- Do not use current-row, validation-row, prediction-row, hidden, or recursively predicted target values as lag inputs.
- Do not fit preprocessing on all rows before validation scoring.
- Do not hard-code any local development column names.

## Success Criteria

- Feature matrices have matching columns and finite numeric values where possible.
- Feature notes are included in `report_context.json`.
- Panel history safety diagnostics pass or the feature set is skipped.
- `feature_diagnostics.json` records feature sets tried and the selected feature set.

## Fallback

If no usable basic features exist, use a constant feature so baseline models can still run. If panel history fails, skip it and continue with basic features.

## Update Notes

When modifying this stage, also update:

- `config/workflow_manifest.json` if artifacts or modules change.
- relevant tests/checkers.
- report context if the output shown in `report.pdf` changes.
