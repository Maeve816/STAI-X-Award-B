# Report Generator

## Purpose

The Award B report generator creates `report.md`, `report.pdf`, `report_context.json`, and `report_assets/` automatically from pipeline artifacts. It is designed for the official one-prompt evaluation flow where the pipeline must produce a readable `report.pdf` without manual editing.

## Design

The report pipeline has three layers:

1. `build_report_context(...)` normalizes parser, inspection, schema, model, submission, and runtime details into JSON-serializable context.
2. `write_markdown_report(...)` writes a structured markdown report with required sections.
3. `render_pdf_report(...)` renders a professional PDF with ReportLab tables, headings, page numbers, and wrapped text.

`write_report_bundle(...)` runs all three layers and writes:

- `report.md`
- `report.pdf`
- `report_context.json`
- `report_assets/`

## Required Sections

The generated report includes:

1. Executive Summary
2. Dataset Overview
3. Task and Schema Inference
4. Data Quality and Leakage Checks
5. Validation Design
6. Feature Engineering
7. Models Tested
8. Final Model Selection
9. Submission Checks
10. Limitations and Risks
11. Reproducibility Notes

## PDF Rendering

The PDF uses `reportlab`, which is already included in the lightweight Award B requirements. The renderer uses:

- Letter page size;
- readable body and table fonts;
- wrapped paragraphs;
- compact tables;
- page footers and page numbers;
- a monochrome/simple color scheme.

If rich rendering fails, the pipeline writes a minimal fallback PDF and records the warning in `analysis_summary.json`.

## Report Checks

Run the checker from the repository root:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\check_report.py --pdf award_b_workspace\reports\local_task_a_dry_run\report.pdf --markdown award_b_workspace\reports\local_task_a_dry_run\report.md --context award_b_workspace\reports\local_task_a_dry_run\report_context.json
```

The checker verifies:

- PDF exists and is larger than a minimal threshold;
- markdown exists;
- required section titles are present;
- context JSON exists;
- context contains `task`, `data`, `models`, and `submission`;
- target, row ID, selected model, submission status, and limitations are present.

## Independent Rendering

Render from markdown:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\render_report.py --markdown path\to\report.md --pdf path\to\report.pdf
```

Render from context:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\render_report.py --context path\to\report_context.json --pdf path\to\report.pdf
```

## Integration

`run_award_b.py` calls `run_award_b_analysis(...)`, which now always writes a report bundle after submission validation. Report generation failures do not stop the whole run if a valid submission can still be written.
