# Award B Setup Stage 6.5 Summary

## Scope

Step 6.5 refactors Award B agent instructions into a concise official orchestrator, modular stage files, and a machine-readable workflow manifest.

No Award A files, submissions, or data files were modified. The model zoo was not expanded. No heavy dependencies were added.

## Files Created or Updated

- `CLAUDE.md`
- `agents.md`
- `agent_instructions/README.md`
- `agent_instructions/00_mission_and_constraints.md`
- `agent_instructions/01_file_discovery.md`
- `agent_instructions/02_data_description_parsing.md`
- `agent_instructions/03_schema_inference.md`
- `agent_instructions/04_data_inspection.md`
- `agent_instructions/05_validation_design.md`
- `agent_instructions/06_feature_engineering.md`
- `agent_instructions/07_modeling_and_selection.md`
- `agent_instructions/08_submission_generation.md`
- `agent_instructions/09_report_generation.md`
- `agent_instructions/10_observation_and_quality_gates.md`
- `agent_instructions/11_fallbacks_and_failure_modes.md`
- `agent_instructions/12_official_run_protocol.md`
- `config/workflow_manifest.json`
- `scripts/check_agent_workflow.py`
- `scripts/print_workflow_summary.py`
- `docs/AGENT_WORKFLOW_ARCHITECTURE.md`
- `README.md`

## Why This Changed

The official Claude Code run should not spend tokens reading long maintenance documentation. `CLAUDE.md` now contains only the mission, official outputs, non-negotiable rules, default command, workflow order, fallback policy, quality gates, and pointers to details.

Detailed stage instructions are available only when debugging or modifying a specific stage.

## Token-Efficiency Measures

- `CLAUDE.md` is short and stable.
- Stage files are compact and focused.
- `workflow_manifest.json` gives agents a quick machine-readable map.
- `print_workflow_summary.py` prints a compact overview without loading every instruction file.
- `agents.md` separates development maintenance guidance from official runtime instructions.

## Validation Results

Validation commands:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\check_agent_workflow.py
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\print_workflow_summary.py
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_official_style_synthetic_demo.py
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_synthetic_stress_tests.py --generate --quick
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_award_b.py --data-dir award_a_workspace\data\input\staix-challenge --description award_b_workspace\templates\data_description_task_a_local.md --output-dir award_b_workspace\reports\local_task_a_dry_run --quick --invoke-chatgpt-subagent-test
```

Results:

- Agent workflow checker: pass
- `CLAUDE.md` word count: 924
- Stage instruction files: 13
- Workflow summary printer: pass
- Official-style synthetic demo: pass
- Synthetic stress tests: 11 / 11 passed
- Synthetic stress report quality: 11 / 11 passed
- Local Task A dry-run: pass
- Local Task A report quality: pass
- Pytest suite: 8 passed

Detailed workflow check output is recorded in:

- `reports/agent_workflow_check.json`
- `reports/agent_workflow_check.md`

## Current Robustness Status

- Official-style synthetic demo: pass.
- Synthetic stress tests: 11 / 11 passing.
- Local Task A dry-run: pass.
- `award_b_workspace/data/`: must remain empty except `.gitkeep`.
- Actual repository-root `submission.csv` and `report.pdf`: not created during local tests.

## Step 7 Follow-Up

Step 7 has now implemented leakage-safe generic panel history features and a modest priority-scheduled CPU model zoo. The planned manifest entry was replaced by current workflow references to `src/panel_history.py`, `feature_diagnostics.json`, `panel_history_diagnostics.json`, `validation_plan.json`, and `model_selection.json`.

See:

- `docs/PANEL_HISTORY_FEATURES.md`
- `docs/MODEL_ZOO_AND_SELECTION.md`
- `docs/AWARD_B_SETUP_STAGE_7_SUMMARY.md`
