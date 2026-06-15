# Local Task A Dry-Run

Task A data may be used only as a local dry-run fixture. It must not be copied into `award_b_workspace/data/`.

Run from the combined repository root:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_award_b.py ^
  --data-dir award_a_workspace\data\input\staix-challenge ^
  --description award_b_workspace\templates\data_description_task_a_local.md ^
  --output-dir award_b_workspace\reports\local_task_a_dry_run ^
  --quick ^
  --invoke-chatgpt-subagent-test
```

Expected outputs:

- `submission.csv`
- `report.pdf`
- `report.md`
- `schema_inference.json`
- `data_inspection.json`
- `model_diagnostics.csv`
- `analysis_summary.json`
- `subagent_simulated_review.md`

The dry-run submission is not expected to be competitive. It only demonstrates generic parsing, schema inference, minimal modeling, output writing, and validation.
