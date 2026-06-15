# Agent Workflow Architecture

## Purpose

Award B is evaluated through a single Claude Code prompt: `Do the data analysis.` The instruction system must therefore be reliable, concise, and easy to maintain. Step 6.5 refactors the guidance into a layered architecture so the official runtime instructions stay short while development details remain available when needed.

The key idea is separation of roles:

- `CLAUDE.md` is the official orchestrator.
- `agent_instructions/` contains stage-specific maintenance notes.
- `config/workflow_manifest.json` is the machine-readable contract.
- `agents.md` guides Codex and future development agents.

This keeps token use low during official execution while preserving enough structure for future updates.

## `CLAUDE.md`

`CLAUDE.md` is the file Claude Code should rely on during official evaluation. It contains the mission, required root outputs, non-negotiable rules, default command, stage order, fallback policy, quality gates, and pointers to detailed files.

It is intentionally concise. It tells Claude enough to run the pipeline even if no other instruction file is opened. It also explains when to inspect stage-specific files: only when debugging, modifying, or verifying that specific stage.

## `agent_instructions/`

The `agent_instructions/` directory contains one compact file per workflow stage. These files are not meant to be long essays. They document purpose, inputs, outputs, main code, required behavior, forbidden behavior, success criteria, fallback behavior, and update notes.

The current stages are:

1. mission and constraints;
2. file discovery;
3. data description parsing;
4. schema inference;
5. data inspection;
6. validation design;
7. feature engineering;
8. modeling and selection;
9. submission generation;
10. report generation;
11. observation and quality gates;
12. fallbacks and failure modes;
13. official run protocol.

These files help future maintainers update one stage without reading the entire repository. For example, future panel-history features should update the feature-engineering instruction and manifest, not the entire instruction tree.

## `workflow_manifest.json`

`config/workflow_manifest.json` provides the machine-readable workflow contract. It lists official outputs, the default command, stage IDs, stage names, instruction files, primary code files, declared outputs, fallback behavior, and current/planned status.

The manifest gives checkers and agents a compact way to understand the pipeline without opening every markdown file. It also prevents drift: if a stage gains a new module or output, the manifest should change with the code.

Step 7 promotes panel-history features into the current workflow contract. Step 8 adds the validation registry and metric helpers. The manifest now includes `src/panel_history.py`, `src/metrics.py`, and diagnostics artifacts used to audit leakage safety and validation quality.

## `agents.md`

`agents.md` is for development agents such as Codex. It is not part of the official runtime prompt strategy. It explains the maintenance process:

1. identify the affected stage;
2. modify source code;
3. update the matching stage instruction;
4. update the manifest if modules or outputs change;
5. update report context and docs if outputs change;
6. run validation commands.

This distinction matters because development agents often need broader maintenance context, while the official Claude Code run needs only the stable orchestrator and committed pipeline.

## Token Efficiency

The official evaluation has a large but finite token budget. The instruction architecture avoids unnecessary token use by keeping `CLAUDE.md` short and using stage files as optional references. Claude should not read every stage file by default. It should start with the default command and inspect only the stage file related to a concrete failure or modification need.

`scripts/print_workflow_summary.py` supports this strategy by printing a compact manifest summary. `scripts/check_agent_workflow.py` validates the architecture without requiring manual inspection.

## Update Workflow

When changing any part of the pipeline:

- update the source module or script;
- update the matching `agent_instructions/XX_*.md`;
- update `config/workflow_manifest.json` if code files, outputs, or fallbacks change;
- update report context/checkers if the generated report changes;
- update docs or README only if user-facing behavior changes;
- run `scripts/check_agent_workflow.py`;
- run the official-style synthetic demo;
- run synthetic stress tests if the change touches parser, schema, features, models, submission, or reporting.

Avoid broad instruction rewrites for narrow code changes.

## Future Step 8+ Support

Step 7 added leakage-safe panel target-history features and modest priority-scheduled model tiers. Step 8 added automatic validation strategies, block-aware metrics, fold-safe feature construction, and model tie-breakers. Future feature, modeling, or validation changes should follow the same pattern: update the source module, stage instruction, manifest, report context, tests, and stage summary together.

Future modeling or validation improvements should follow the same pattern: update the stage file, manifest, report context, and tests together.

## Validation Checklist

Run from the combined repository root:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\check_agent_workflow.py
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\print_workflow_summary.py
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_official_style_synthetic_demo.py
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_synthetic_stress_tests.py --generate --quick
```

Also confirm that `award_b_workspace/data/` remains empty except `.gitkeep` and that no root `submission.csv` or `report.pdf` was created during local tests.
