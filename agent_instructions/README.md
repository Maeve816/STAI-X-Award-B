# Agent Instruction Modules

These files provide compact, stage-specific guidance for maintaining the Award B autonomous analysis workflow.

`CLAUDE.md` is the official orchestrator used during evaluation. It contains the non-negotiable rules and the default command. The files in this directory are for targeted debugging, maintenance, and future updates. Do not make the official agent read every stage file unless a specific stage needs inspection.

Keep these files short. Prefer pointers to source modules, scripts, and manifest entries rather than repeating full README content. If a stage changes, update the matching `XX_*.md` file and `config/workflow_manifest.json`. If a generated report changes, update the report context and relevant checkers.

Validation helpers:

- `scripts/check_agent_workflow.py`
- `scripts/print_workflow_summary.py`

The workflow contract lives in `config/workflow_manifest.json`.
