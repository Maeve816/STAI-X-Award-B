# Award B Development Agent Notes

## Purpose

This file tells development agents how the Award B instruction system is organized and how to update it safely. It is for Codex and future maintenance agents, not for the official Claude Code runtime.

## Important Distinction

- `CLAUDE.md` is the concise official orchestrator used by Claude Code during evaluation.
- `agent_instructions/*.md` contains modular stage instructions for targeted debugging and updates.
- `config/workflow_manifest.json` is the machine-readable workflow contract.
- `agents.md` is this maintenance guide for development agents.

## Files and Roles

- `CLAUDE.md`: official mission, rules, command, fallback policy, and quality gates.
- `agent_instructions/`: compact per-stage guidance.
- `config/workflow_manifest.json`: stage IDs, instruction files, code files, outputs, fallbacks, and status.
- `scripts/check_agent_workflow.py`: validates instruction architecture consistency.
- `src/`: implementation modules.
- `scripts/run_award_b.py`: main pipeline entry point.
- `docs/`: stage summaries and design notes.
- `README.md`: outward-facing project overview.

## Modification Workflow

1. Identify the affected workflow stage.
2. Modify the source code.
3. Update the corresponding `agent_instructions/XX_*.md`.
4. Update `workflow_manifest.json` if artifacts, modules, outputs, or fallbacks change.
5. Update report context and docs if generated outputs change.
6. Run `check_agent_workflow.py`.
7. Run `run_official_style_synthetic_demo.py`.
8. If relevant, run `run_synthetic_stress_tests.py --generate --quick`.
9. Do not update unrelated stages.

## When You Change a Stage

Keep stage instructions aligned with actual code. If a new output appears in `report.pdf`, ensure `report_context.json`, report checks, and relevant docs are updated. If a new module becomes part of the official path, add it to the manifest. If a feature is planned but not implemented, mark it as `planned`.

## Token-Efficiency Rules

- Keep `CLAUDE.md` short and stable.
- Keep stage files compact.
- Avoid duplicating full README content in instructions.
- Use pointers instead of long repeated text.
- Do not make official Claude read all detailed docs unless debugging.

## Validation Commands

Combined repository, Windows:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\check_agent_workflow.py
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\print_workflow_summary.py
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_official_style_synthetic_demo.py
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_synthetic_stress_tests.py --generate --quick
```

Standalone Award B repository:

```bash
python scripts/check_agent_workflow.py
python scripts/print_workflow_summary.py
python scripts/run_official_style_synthetic_demo.py
python scripts/run_synthetic_stress_tests.py --generate --quick
```

## Do Not

- Do not modify Award A.
- Do not put local-development hardcoding into official Award B instructions.
- Do not expand the model zoo during instruction refactors.
- Do not write root outputs during local tests.
- Do not put data in `award_b_workspace/data/`.
- Do not add heavy dependencies.
