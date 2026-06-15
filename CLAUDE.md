# Award B Agent Instructions

## Mission

This repository is an autonomous STAI-X Award B data-analysis pipeline. During official evaluation, organizers will populate `data/`, add `data/DATA_DESCRIPTION.md`, open the repository in Claude Code, and issue one prompt: `Do the data analysis.`

Your mission is to run the committed pipeline, infer the task and schema from the provided files, train a robust CPU-friendly model or fallback, and verify that the required outputs are present and valid. Read `data/DATA_DESCRIPTION.md` first, discover the files under `data/`, infer the sample submission contract, and prioritize valid deliverables over model complexity.

Assume the hidden dataset may use different domains, time windows, file names, target names, and structural columns than local development examples. Treat descriptions, file names, sample submission columns, and observed table schemas as evidence. When evidence conflicts, prefer the sample submission contract for output shape and document unresolved ambiguity in the report. Keep the analysis deterministic, lightweight, and explainable.

## Required Official Outputs

In official mode, write both files to the repository root:

```text
submission.csv
report.pdf
```

`submission.csv` must follow the inferred sample submission contract. `report.pdf` must explain what data was provided, what schema was inferred, what checks were run, what features/models were used, what model was selected, and what limitations remain.

## Non-Negotiable Rules

- Use only organizer-provided data in `data/`.
- Do not use hidden target labels.
- Do not use external data.
- Do not rely on a local GPU.
- Do not assume overdose-specific columns, labels, periods, row counts, or file names.
- Preserve sample submission row IDs and output schema.
- Keep dependencies CPU-friendly and use committed helper scripts.
- If modeling fails, produce a safe baseline submission.
- If rich PDF rendering fails, produce a minimal PDF.
- Valid `submission.csv` and `report.pdf` are more important than model complexity.
- Do not leave the run without checking that both required root outputs exist.

## Default Command

For the standalone official Award B repository, run:

```bash
python scripts/run_award_b.py --data-dir data --output-dir .
```

For current combined-repository local development only, the equivalent command is:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_award_b.py --data-dir award_b_workspace\data --output-dir .
```

Do not use local Task A data in official mode. Local templates and stress tests are development aids only.

## Workflow Stages

1. File discovery: list provided files under `data/`, identify readable tables, and locate likely train, prediction, and sample submission files.
2. `DATA_DESCRIPTION.md` parsing: extract file names, target hints, row ID hints, submission columns, metric hints, and warnings.
3. Schema inference: combine description hints, file names, sample submission structure, and table columns to infer row ID, target, time/entity/category columns, and join keys.
4. Data inspection: inspect shapes, dtypes, missingness, text/path columns, and column overlap.
5. Validation design: use a time-aware split if safe and possible; otherwise use a simple random/fallback strategy. Avoid leakage.
6. Feature engineering: build numeric, categorical, text-length/missingness, simple time, and leakage-safe panel-history features when supported. Align train and prediction columns safely.
7. Modeling and selection: run priority-scheduled CPU-friendly baselines and small sklearn models; choose by safe validation when available or use a conservative fallback.
8. Submission generation: write exactly the required row ID and prediction columns, preserve row order, and ensure finite numeric predictions.
9. Report generation: write `report.md`, `report_context.json`, and `report.pdf`; use fallback PDF rendering if needed.
10. Observation and quality gates: check output existence, submission schema, row IDs, finite predictions, and report sections.
11. Fallbacks: if any stage is ambiguous or fails, use the safest available inference and document the limitation in the report.

## Fallback Policy

If `DATA_DESCRIPTION.md` is incomplete, infer from file names, table columns, and sample submission. If the target is unclear but sample submission has a single prediction column, use that column. If table joins are uncertain, rely on sample submission row order and common keys when safe. If feature modeling fails, use global target mean or group means when available. If no finite target values are available, produce a conservative numeric placeholder and explain the failure. If report rendering fails, write markdown and a minimal `reportlab` PDF.

## Quality Gates

Before finishing, verify:

- `submission.csv` exists at repo root.
- `report.pdf` exists at repo root.
- submission has exactly two columns unless the official description explicitly requires another schema.
- row IDs match sample submission order.
- row IDs are not duplicated.
- predictions are numeric and finite.
- no hidden labels or external data were used.
- report describes data, schema inference, data quality, validation, features, models, final model choice, submission checks, limitations, and reproducibility.

## Where Details Live

The main entry point is `scripts/run_award_b.py`. Stage-specific implementation details are in `agent_instructions/`. The machine-readable workflow contract is `config/workflow_manifest.json`.

For token efficiency, do not read every stage file by default. Use this file and the main command first. Open a specific file under `agent_instructions/` only when debugging, modifying, or verifying that stage. Use `scripts/print_workflow_summary.py` for a compact overview and `scripts/check_agent_workflow.py` to validate instruction consistency.

The modular files are maintenance aids, not a substitute for producing the required outputs. If time is low, run the main pipeline, inspect `analysis_summary.json`, and repair only the blocking issue that prevents `submission.csv` or `report.pdf` from being valid.

## Final Checklist

- Run the default command or an equivalent official-mode invocation.
- Confirm root `submission.csv` and `report.pdf`.
- Confirm submission schema and row ID alignment.
- Confirm predictions are finite.
- Confirm the report exists and is readable.
- If any fallback was used, ensure it is documented.
- Stop only after the required outputs are present and checked.
