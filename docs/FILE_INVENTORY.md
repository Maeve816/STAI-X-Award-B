# File Inventory

Workspace path: `award_b_workspace/`

## Summary

- Created files: 36, including one ignored validation artifact in `reports/`.
- Copied local development reference files: 14.
- Rules document included: no; use `docs/AWARD_B_RULES_SUMMARY.md` for the repo-safe rules summary.
- Award A data copied: partial local-dev copy only; images were not copied.
- Suggested Award A reference reports copied: all requested reports were found.

## Created Files

Tracked-safe scaffold files:

- `.gitignore`
- `README.md`
- `CLAUDE.md`
- `requirements.txt`
- `pyproject.toml`
- `.claude/settings.json`
- `.claude/README.md`
- `data/.gitkeep`
- `docs/AWARD_B_RULES_SUMMARY.md`
- `docs/DATA_HANDLING_POLICY.md`
- `docs/TASK_A_REFERENCE_NOTES.md`
- `docs/REPO_SPLIT_PLAN.md`
- `docs/FILE_INVENTORY.md`
- `docs/SETUP_SUMMARY.md`
- `src/__init__.py`
- `src/award_b_agent.py`
- `src/task_parser.py`
- `src/data_inspector.py`
- `src/schema_inference.py`
- `src/validation.py`
- `src/features.py`
- `src/models.py`
- `src/submission.py`
- `src/reporting.py`
- `scripts/run_award_b.py`
- `scripts/check_submission.py`
- `scripts/render_report.py`
- `templates/report_template.md`
- `templates/award_b_first_notebook_cell.md`
- `tests/README.md`
- `tests/test_smoke_imports.py`

Local-dev-only files:

- `local_dev/README.md`
- `local_dev/task_a_data/README.md`
- `local_dev/task_a_data/MANIFEST.md`
- `local_dev/task_a_data/IMAGE_MANIFEST.md`

Generated ignored validation artifact:

- `reports/scaffold_report.md`

## Copied Files

Local-dev-only data copies:

| Destination | Source | Safety |
|---|---|---|
| `local_dev/task_a_data/staix-challenge/sample_submission.csv` | `data/input/staix-challenge/sample_submission.csv` | Local-dev-only, ignored |
| `local_dev/task_a_data/staix-challenge/train/dose_sys_train.csv` | `data/input/staix-challenge/train/dose_sys_train.csv` | Local-dev-only, ignored |
| `local_dev/task_a_data/staix-challenge/train/covariates.csv` | `data/input/staix-challenge/train/covariates.csv` | Local-dev-only, ignored |
| `local_dev/task_a_data/staix-challenge/val/covariates.csv` | `data/input/staix-challenge/val/covariates.csv` | Local-dev-only, ignored |
| `local_dev/task_a_data/staix-challenge/period_id_map.json` | `data/input/staix-challenge/period_id_map.json` | Local-dev-only, ignored |
| `local_dev/task_a_data/staix-challenge/Data_Description.md` | `data/input/staix-challenge/Data_Description.md` | Local-dev-only, ignored |

Local-dev-only report copies:

| Destination | Source | Safety |
|---|---|---|
| `local_dev/task_a_reference_reports/task_A_unused_data_inspection.md` | `reports/task_A_unused_data_inspection.md` | Local-dev-only, ignored by `local_dev/` |
| `local_dev/task_a_reference_reports/task_A_unused_data_schema.json` | `reports/task_A_unused_data_schema.json` | Local-dev-only, ignored by `local_dev/` |
| `local_dev/task_a_reference_reports/task_A_text_drop_final_recommendation.md` | `reports/task_A_text_drop_final_recommendation.md` | Local-dev-only, ignored by `local_dev/` |
| `local_dev/task_a_reference_reports/task_A_text_temporal_scoreboard_summary.md` | `reports/task_A_text_temporal_scoreboard_summary.md` | Local-dev-only, ignored by `local_dev/` |
| `local_dev/task_a_reference_reports/task_A_full_gap_neural_addon_summary.md` | `reports/task_A_full_gap_neural_addon_summary.md` | Local-dev-only, ignored by `local_dev/` |
| `local_dev/task_a_reference_reports/task_A_neural_strict_confirmation_summary.md` | `reports/task_A_neural_strict_confirmation_summary.md` | Local-dev-only, ignored by `local_dev/` |
| `local_dev/task_a_reference_reports/task_A_gru_blend_final_candidate_summary.md` | `reports/task_A_gru_blend_final_candidate_summary.md` | Local-dev-only, ignored by `local_dev/` |
| `local_dev/task_a_reference_reports/task_A_gru_blend_final_candidate_recommendation.md` | `reports/task_A_gru_blend_final_candidate_recommendation.md` | Local-dev-only, ignored by `local_dev/` |

## Requested Items Not Found or Not Copied

- No PDF or markdown version of the STAI-X rules document was found.
- No requested reference report was missing.
- The full Task A image tree was not copied. An image manifest was created instead because 4284 PNG files were present in the source tree.
- Raw compressed data archives were not copied.
