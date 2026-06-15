# Stage 04 — Data Inspection

## Purpose

Summarize the provided data so the agent can assess quality, feature availability, and reporting needs.

## Inputs

- Data directory.
- Inferred schema.

## Outputs

- `data_inspection.json`.
- Table summaries shown in `report.pdf`.

## Main Code

- `src/data_inspector.py`

## Required Behavior

- Record table shapes, columns, dtypes, missing rates, numeric summaries, and categorical cardinalities.
- Identify text-like and path/image-like columns for safe handling.
- Support lightweight sampling so inspection remains fast.
- Surface duplicate ID and column-overlap concerns when available.

## Forbidden Behavior

- Do not load large binary/image content.
- Do not treat inspection warnings as fatal if a valid submission can still be produced.
- Do not expose hidden labels.

## Success Criteria

- Report context contains enough data-quality information for the final PDF.
- Downstream stages know which columns are numeric, categorical, text-like, or path-like.

## Fallback

If a table sample cannot be read, record a warning and continue with other files.

## Update Notes

When modifying this stage, also update:

- `config/workflow_manifest.json` if artifacts or modules change.
- relevant tests/checkers.
- report context if the output shown in `report.pdf` changes.
