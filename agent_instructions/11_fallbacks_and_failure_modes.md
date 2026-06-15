# Stage 11 — Fallbacks and Failure Modes

## Purpose

Define how the autonomous pipeline should recover when data or modeling is incomplete.

## Inputs

- Warnings and exceptions from any previous stage.
- Sample submission if available.
- Target values if available.

## Outputs

- Safe `submission.csv`.
- Minimal or full `report.pdf`.
- Warnings in `analysis_summary.json` and report context.

## Main Code

- `src/award_b_agent.py`
- `src/submission.py`
- `src/reporting.py`
- `src/models.py`

## Required Behavior

- If parsing fails, infer from files and sample submission.
- If schema is ambiguous, prefer sample submission order and conservative assumptions.
- If train/prediction covariates differ, align safe shared columns and impute missing values.
- If validation is impossible, document the limitation and select conservatively.
- If time-aware validation cannot be built, fall back to the next supported strategy in order: last-block, group holdout, random holdout, then none.
- If block metric inference is ambiguous, report regular MAE and use conservative model selection.
- If model training fails, use mean or group-mean baseline.
- If panel-history feature generation fails or safety cannot be verified, skip panel history and use basic features.
- If optional Tier 2 models are too slow or too large, skip them and record the reason.
- If report rendering fails, write minimal PDF.

## Forbidden Behavior

- Do not terminate without a submission when sample submission and a target name are inferable.
- Do not use hidden labels.
- Do not use unsafe lag/history features as a fallback.
- Do not fabricate high-confidence schema claims.
- Do not hide fallback use from the report.

## Success Criteria

- The run still produces required outputs.
- The report explains what failed and what fallback was used.
- Artifact JSON files record validation, feature, panel-history, and model-selection fallback decisions.

## Fallback

Use the safest finite prediction vector available. If all learned models fail, use global mean, group mean, safe panel-history baseline, or a conservative placeholder.

## Update Notes

When modifying this stage, also update:

- `config/workflow_manifest.json` if artifacts or modules change.
- relevant tests/checkers.
- report context if the output shown in `report.pdf` changes.
