# Stage 08 — Submission Generation

## Purpose

Write a valid `submission.csv` matching the inferred sample submission contract.

## Inputs

- Sample submission table.
- Selected prediction vector.
- Inferred row ID and target columns.

## Outputs

- `submission.csv`.
- Submission validation result.

## Main Code

- `src/submission.py`
- `scripts/check_submission.py`

## Required Behavior

- Write exactly two columns: row ID and target prediction, unless the official description explicitly requires otherwise.
- Preserve sample submission row order.
- Preserve the inferred row ID column name and target column name.
- Ensure predictions are numeric and finite.
- Clip predictions to nonnegative values when the target appears nonnegative and document this in write notes.

## Forbidden Behavior

- Do not add extra diagnostic columns.
- Do not reorder rows.
- Do not invent row IDs.
- Do not leave NaN or infinite predictions.

## Success Criteria

- Row count matches sample submission.
- Row IDs align with sample submission.
- No duplicated row IDs.
- Predictions are numeric and finite.

## Fallback

If selected model predictions are invalid, replace them with safe baseline predictions before writing.

## Update Notes

When modifying this stage, also update:

- `config/workflow_manifest.json` if artifacts or modules change.
- relevant tests/checkers.
- report context if the output shown in `report.pdf` changes.
