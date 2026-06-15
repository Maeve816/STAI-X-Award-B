# Stage 01 — File Discovery

## Purpose

Discover available input files and identify candidate tabular resources without assuming a fixed layout.

## Inputs

- `data/` directory.
- File names and paths mentioned in `DATA_DESCRIPTION.md`.

## Outputs

- File inventory used by schema inference.
- `data_inspection.json`.

## Main Code

- `src/data_inspector.py`
- `scripts/run_award_b.py`

## Required Behavior

- Recursively list files under the provided data directory.
- Support CSV, Parquet, JSON, and JSONL where implemented.
- Record paths, suffixes, sizes, table shapes, columns, and dtypes.
- Identify sample submission candidates by path/name and by parser hints.
- Continue with available files if optional files are absent.

## Forbidden Behavior

- Do not require local development folders.
- Do not assume fixed train/validation directory names.
- Do not fail because unrelated or unreadable optional files exist.

## Success Criteria

- The pipeline has enough file metadata to infer table roles.
- Unreadable optional files produce warnings, not fatal errors.

## Fallback

If a file cannot be read as a table, keep it in the inventory and continue. Use sample submission and parser hints to recover roles.

## Update Notes

When modifying this stage, also update:

- `config/workflow_manifest.json` if artifacts or modules change.
- relevant tests/checkers.
- report context if the output shown in `report.pdf` changes.
