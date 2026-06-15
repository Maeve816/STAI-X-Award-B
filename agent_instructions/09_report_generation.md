# Stage 09 — Report Generation

## Purpose

Generate a readable analysis report that explains the automated procedure and output checks.

## Inputs

- Parsed description.
- Data inspection.
- Schema inference.
- Model diagnostics.
- Submission validation.
- Runtime metadata.
- Feature diagnostics, panel-history diagnostics, validation plan, and model selection metadata when available.

## Outputs

- `report.md`.
- `report.pdf`.
- `report_context.json`.
- `report_assets/`.

## Main Code

- `src/reporting.py`
- `scripts/check_report.py`

## Required Behavior

- Build a JSON-serializable report context.
- Write markdown with required sections.
- Render a professional PDF using `reportlab`.
- Include task, data, schema, data quality, validation, features, models, final model, submission checks, limitations, and reproducibility.
- In Feature Engineering, describe whether panel target-history features were enabled, which time/group columns were used, the leakage policy, and whether safety diagnostics passed.
- In Validation Design, describe the selected strategy, number of primary/diagnostic folds, time/group columns, metric, block column if any, and leakage-safety policy.
- In Models Tested, include model tier, feature set, selected validation metric when available, skipped models, and selected model.
- In Limitations, explain that diagnostic folds do not replace time-primary folds and that recursive forecast validation is not implemented yet.

## Forbidden Behavior

- Do not require external PDF tools.
- Do not fail the entire run if rich PDF rendering fails.
- Do not omit limitations or fallback notes.

## Success Criteria

- `report.pdf` exists and passes report quality checks.
- `report.md` and `report_context.json` exist for debugging.
- Report mentions panel history when it is enabled and records why it was disabled when unavailable.

## Fallback

If rich rendering fails, write a minimal PDF with essential schema, model, submission, and limitation details.

## Update Notes

When modifying this stage, also update:

- `config/workflow_manifest.json` if artifacts or modules change.
- relevant tests/checkers.
- report context if the output shown in `report.pdf` changes.
