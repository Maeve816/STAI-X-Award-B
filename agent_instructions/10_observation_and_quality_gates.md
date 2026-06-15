# Stage 10 — Observation and Quality Gates

## Purpose

Verify required outputs and catch obvious failures before the run ends.

## Inputs

- `submission.csv`.
- `report.pdf`.
- `report.md`.
- `report_context.json`.
- Sample submission table.
- Inferred schema.

## Outputs

- Submission checker result.
- Report checker result.
- Simulated reviewer result during local development.

## Main Code

- `src/reviewer_checklist.py`
- `scripts/check_submission.py`
- `scripts/check_report.py`

## Required Behavior

- Confirm required outputs exist.
- Check submission row count, exact columns, row ID order, duplicate IDs, numeric predictions, and finite values.
- Check report sections, context keys, and PDF size.
- Check panel-history diagnostics when present: validation target usage must be false and safety status must not fail.
- Check `validation_plan.json`, `validation_results.csv`, `validation_results_summary.json`, `validation_metric_diagnostics.json`, `feature_diagnostics.json`, and `model_selection.json` when produced.
- Check that time-primary validation is not overridden by diagnostic group/random folds.
- Check that report text includes the validation strategy and metric.
- Record warnings without hiding them.
- During local tests, confirm root outputs are not accidentally written.

## Forbidden Behavior

- Do not skip checks because modeling succeeded.
- Do not silently ignore invalid submission shape.
- Do not treat a missing report as acceptable.
- Do not ignore a failed panel-history leakage audit.

## Success Criteria

- Official outputs exist in the expected location.
- Submission and report checks pass or have only documented non-blocking warnings.
- Leakage-safety diagnostics pass whenever panel target-history features are used.

## Fallback

If a quality gate fails, repair the output if possible. If not possible, write the safest available fallback and document the issue.

## Update Notes

When modifying this stage, also update:

- `config/workflow_manifest.json` if artifacts or modules change.
- relevant tests/checkers.
- report context if the output shown in `report.pdf` changes.
