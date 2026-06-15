# Stage 00 — Mission and Constraints

## Purpose

Define the official Award B operating boundaries for the autonomous pipeline.

## Inputs

- Organizer-provided files under `data/`.
- `data/DATA_DESCRIPTION.md`.
- Committed code, configuration, and instructions.

## Outputs

- `submission.csv` in the repository root.
- `report.pdf` in the repository root.

## Main Code

- `scripts/run_award_b.py`
- `src/award_b_agent.py`
- `CLAUDE.md`

## Required Behavior

- Run autonomously after the single official prompt.
- Infer the task and schema from the provided data.
- Use CPU-friendly dependencies only.
- Prefer a valid submission and report over complex modeling.
- Document limitations and fallbacks in the report.

## Forbidden Behavior

- Do not use hidden target labels.
- Do not use external data.
- Do not rely on local GPU.
- Do not hard-code local-development domain fields, labels, row counts, or file names.
- Do not require human intervention after the prompt.

## Success Criteria

- Required root outputs exist.
- Submission schema matches the inferred sample submission contract.
- Report explains the analysis procedure and remaining risks.

## Fallback

If any stage fails, use the safest available baseline and explain the issue in `report.pdf`.

## Update Notes

When modifying this stage, also update:

- `config/workflow_manifest.json` if artifacts or modules change.
- relevant tests/checkers.
- report context if the output shown in `report.pdf` changes.
