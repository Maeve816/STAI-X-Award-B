"""Quality checks for generated Award B reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REQUIRED_SECTIONS = [
    "## 1. Executive Summary",
    "## 2. Dataset Overview",
    "## 3. Task and Schema Inference",
    "## 4. Data Quality and Leakage Checks",
    "## 5. Validation Design",
    "## 6. Feature Engineering",
    "## 7. Models Tested",
    "## 8. Final Model Selection",
    "## 9. Submission Checks",
    "## 10. Limitations and Risks",
    "## 11. Reproducibility Notes",
]


def check_report_quality(
    pdf_path: str | Path,
    markdown_path: str | Path | None = None,
    context_path: str | Path | None = None,
    min_pdf_size_bytes: int = 5000,
) -> dict[str, Any]:
    """Return pass/warning/fail report quality diagnostics."""
    pdf = Path(pdf_path)
    markdown = Path(markdown_path) if markdown_path else None
    context_file = Path(context_path) if context_path else None
    errors: list[str] = []
    warnings: list[str] = []
    details: dict[str, Any] = {}

    if not pdf.exists():
        errors.append(f"PDF does not exist: {pdf}")
        details["pdf_size_bytes"] = 0
    else:
        size = pdf.stat().st_size
        details["pdf_size_bytes"] = size
        if size < min_pdf_size_bytes:
            warnings.append(f"PDF size is below {min_pdf_size_bytes} bytes: {size}")

    markdown_text = ""
    if markdown:
        if not markdown.exists():
            errors.append(f"Markdown does not exist: {markdown}")
        else:
            markdown_text = markdown.read_text(encoding="utf-8", errors="replace")
            missing_sections = [section for section in REQUIRED_SECTIONS if section not in markdown_text]
            if missing_sections:
                errors.append("Markdown missing required sections: " + ", ".join(missing_sections))
            required_words = ["target", "row id", "selected model", "submission", "limitations"]
            missing_words = [word for word in required_words if word not in markdown_text.lower()]
            if missing_words:
                errors.append("Markdown missing required report concepts: " + ", ".join(missing_words))

    context: dict[str, Any] = {}
    if context_file:
        if not context_file.exists():
            errors.append(f"Context JSON does not exist: {context_file}")
        else:
            try:
                context = json.loads(context_file.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"Could not parse context JSON: {exc}")
            required_context_keys = ["task", "data", "models", "submission"]
            missing_keys = [key for key in required_context_keys if key not in context]
            if missing_keys:
                errors.append("Context missing required keys: " + ", ".join(missing_keys))
            task = context.get("task") or {}
            models = context.get("models") or {}
            submission = context.get("submission") or {}
            for label, value in [
                ("target column", task.get("target_column")),
                ("row ID column", task.get("row_id_column")),
                ("selected model", models.get("selected_model")),
                ("submission status", submission.get("status")),
            ]:
                if value is None or value == "" or value == []:
                    errors.append(f"Context missing {label}.")

    status = "pass" if not errors and not warnings else "warning" if not errors else "fail"
    return {
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "details": details,
    }
