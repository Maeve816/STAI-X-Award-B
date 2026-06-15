# Award B Analysis Report

Generated: `{{ generated_at }}`

## 1. Executive Summary

- Inferred task type: `{{ task_type }}`
- Target column: `{{ target_column }}`
- Row ID column: `{{ row_id_column }}`
- Prediction rows: `{{ prediction_rows }}`
- Selected model: `{{ selected_model }}`
- Submission checks passed: `{{ submission_status }}`

## 2. Dataset Overview

Summarize discovered files, table shapes, key columns, missingness, and feature-column counts.

## 3. Task and Schema Inference

Summarize the parsed `DATA_DESCRIPTION.md`, inferred files, target, row ID, time/entity/category columns, join keys, confidence, and unresolved ambiguity.

## 4. Data Quality and Leakage Checks

Summarize duplicate IDs, missing IDs, train/prediction column overlap, covariate mismatch, hidden target handling, text/path handling, and leakage controls.

## 5. Validation Design

Summarize the available validation strategy and metric.

## 6. Feature Engineering

Summarize numeric, categorical, text-derived, path/image, and time-derived features.

## 7. Models Tested

Summarize model statuses, validation scores if available, and selection markers.

## 8. Final Model Selection

Explain why the selected model was used and whether fallback, clipping, or an ensemble was applied.

## 9. Submission Checks

Summarize output path, exact columns, row count, ID alignment, duplicates, NaN/inf counts, and status.

## 10. Limitations and Risks

Summarize schema uncertainty, limited model zoo, distribution shift, no external data, no GPU/heavy models, and hidden target constraints.

## 11. Reproducibility Notes

Summarize command, Python executable, Python version, random seed, runtime, and generated artifacts.
