# Stage 03 — Schema Inference

## Purpose

Infer the task schema required to build predictions and write a valid submission.

## Inputs

- Parsed description.
- File inventory and table samples.
- Sample submission table.

## Outputs

- `schema_inference.json`.
- Inferred row ID, target, train table, prediction table, sample submission, time columns, entity columns, category columns, join keys, feature columns, and confidence scores.

## Main Code

- `src/schema_inference.py`

## Required Behavior

- Prefer explicit description hints when they match data.
- Use sample submission structure to identify row ID and target.
- Use train table target presence to identify training labels.
- Infer optional time/entity/category columns with generic name and type heuristics.
- Combine description hints, file paths, and table columns.

## Forbidden Behavior

- Do not require local-development field names.
- Do not assume a fixed number of periods or categories.
- Do not mark text/path columns as structural keys when they are content fields.

## Success Criteria

- Row ID and target are inferred with enough confidence to write `submission.csv`.
- Train and prediction tables are resolved or a safe fallback is available.

## Fallback

If schema is ambiguous, use the sample submission first column as row ID and the prediction column as target when possible. Record ambiguity in warnings.

## Update Notes

When modifying this stage, also update:

- `config/workflow_manifest.json` if artifacts or modules change.
- relevant tests/checkers.
- report context if the output shown in `report.pdf` changes.
