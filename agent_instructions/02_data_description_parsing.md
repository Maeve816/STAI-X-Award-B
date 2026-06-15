# Stage 02 — DATA_DESCRIPTION Parsing

## Purpose

Extract structured hints from the free-form `DATA_DESCRIPTION.md` supplied by organizers.

## Inputs

- `data/DATA_DESCRIPTION.md`.

## Outputs

- Parsed description dictionary with file hints, target hints, row ID hints, submission columns, metric hints, structural column hints, and warnings.

## Main Code

- `src/task_parser.py`

## Required Behavior

- Parse common phrases for training files, prediction files, covariates, sample submission, target, row ID, metric, and submission schema.
- Extract file names for CSV, Parquet, and JSON-like inputs.
- Handle complete, partial, vague, or slightly inconsistent descriptions.
- Leave uncertain values as `None` rather than inventing false certainty.

## Forbidden Behavior

- Do not require a fixed markdown structure.
- Do not assume a particular target name.
- Do not treat hidden target labels as available data.

## Success Criteria

- Downstream schema inference receives useful hints.
- Missing or vague descriptions produce warnings without blocking safe fallback.

## Fallback

If parsing is incomplete, rely on file discovery, sample submission columns, and table structure in Stage 03.

## Update Notes

When modifying this stage, also update:

- `config/workflow_manifest.json` if artifacts or modules change.
- relevant tests/checkers.
- report context if the output shown in `report.pdf` changes.
