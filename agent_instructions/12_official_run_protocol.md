# Stage 12 — Official Run Protocol

## Purpose

Describe the expected official repository layout and execution path.

## Inputs

- Final standalone Award B repository.
- Organizer-populated `data/`.
- `data/DATA_DESCRIPTION.md`.

## Outputs

- Root `submission.csv`.
- Root `report.pdf`.

## Main Code

- `scripts/run_award_b.py`
- `CLAUDE.md`
- `config/workflow_manifest.json`

## Required Behavior

- Start from the repository root.
- Run `python scripts/run_award_b.py --data-dir data --output-dir .` unless a better equivalent is necessary.
- Use only committed code and organizer-provided data.
- Keep `data/` empty in the submitted repository before organizers populate it.
- Validate outputs before finishing.

## Forbidden Behavior

- Do not depend on combined-repository paths.
- Do not require local development templates.
- Do not write outputs to a subfolder in official mode.
- Do not request human intervention.

## Success Criteria

- Required root outputs exist and pass checks.
- Report explains the end-to-end autonomous procedure.
- The run remains within Award B time and tool constraints.

## Fallback

If the normal command fails, run the same pipeline through `src.award_b_agent.run_award_b_analysis(data_dir="data", output_dir=".")` and still enforce output checks.

## Update Notes

When modifying this stage, also update:

- `config/workflow_manifest.json` if artifacts or modules change.
- relevant tests/checkers.
- report context if the output shown in `report.pdf` changes.
