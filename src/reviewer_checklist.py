"""Simulated development reviewer for Award B dry-runs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .report_quality import REQUIRED_SECTIONS, check_report_quality


TASK_A_TERMS = [
    "dose_sys_train",
    "rate_per_10000_ed_visits",
    "overdose_category",
]


def run_simulated_reviewer(output_dir: str | Path, schema: dict | None = None) -> dict:
    """Check generated outputs and source for obvious stage 1-3 issues."""
    out = Path(output_dir)
    workspace = Path(__file__).resolve().parents[1]
    findings: list[str] = []
    submission = out / "submission.csv"
    report_pdf = out / "report.pdf"
    report_md = out / "report.md"
    report_context = out / "report_context.json"
    if not submission.exists():
        findings.append("Missing submission.csv.")
    if not report_pdf.exists():
        findings.append("Missing report.pdf.")
    if not report_md.exists():
        findings.append("Missing report.md.")
    if not report_context.exists():
        findings.append("Missing report_context.json.")
    if submission.exists():
        try:
            df = pd.read_csv(submission)
            if len(df.columns) != 2:
                findings.append(f"Submission has {len(df.columns)} columns, expected 2.")
            if df.iloc[:, 0].duplicated().any():
                findings.append("Submission has duplicate row IDs.")
            pred = pd.to_numeric(df.iloc[:, 1], errors="coerce")
            if pred.isna().any():
                findings.append("Submission has non-numeric predictions.")
        except Exception as exc:
            findings.append(f"Could not inspect submission: {exc}")

    if schema:
        for key in ["row_id_column", "target_column", "sample_submission_path", "train_table_path", "validation_table_path"]:
            if not schema.get(key):
                findings.append(f"Missing schema field: {key}.")

    source_hits: list[str] = []
    allowed_source_files = {"reviewer_checklist.py", "synthetic_data.py"}
    for path in (workspace / "src").glob("*.py"):
        if path.name in allowed_source_files:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for term in TASK_A_TERMS:
            if term in text:
                source_hits.append(f"{path.name}: {term}")
    if source_hits:
        findings.append("Task A-specific terms found in core source: " + "; ".join(source_hits))

    if report_md.exists():
        report_text = report_md.read_text(encoding="utf-8", errors="ignore").lower()
        if "limitations" not in report_text:
            findings.append("Report does not mention limitations.")
        for section in REQUIRED_SECTIONS:
            if section.lower() not in report_text:
                findings.append(f"Report missing section: {section}.")
        for phrase in ["target", "row id", "selected model", "submission"]:
            if phrase not in report_text:
                findings.append(f"Report does not mention {phrase}.")

    quality = check_report_quality(report_pdf, report_md, report_context)
    if quality["status"] == "fail":
        findings.extend(f"Report quality error: {error}" for error in quality.get("errors", []))
    elif quality["status"] == "warning":
        findings.extend(f"Report quality warning: {warning}" for warning in quality.get("warnings", []))

    status = "pass" if not findings else "review"
    lines = [
        "# Simulated ChatGPT Sub-Agent Review",
        "",
        f"Status: `{status}`",
        "",
        "## Findings",
        "",
    ]
    lines.extend(f"- {finding}" for finding in findings) if findings else lines.append("- No blocking issues found.")
    lines.extend(["", "## Scope", "", "This is a local simulated reviewer. It does not call external APIs or modify files."])
    review_path = out / "subagent_simulated_review.md"
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"status": status, "findings": findings, "path": str(review_path)}
