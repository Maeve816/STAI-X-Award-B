"""Check the Award B README for required final-submission content."""

from __future__ import annotations

import json
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
README_PATH = WORKSPACE_ROOT / "README.md"
REPORTS_DIR = WORKSPACE_ROOT / "reports"

REQUIRED_SECTIONS = [
    "Overview",
    "Official Evaluation Setting",
    "What This Pipeline Does",
    "Current Implementation Status",
    "Repository Structure",
    "How the Agent Works",
    "Local Development Setup",
    "Running Synthetic Stress Tests",
    "Expected Official Run",
    "Outputs",
    "Data Handling Policy",
    "Current Model Zoo",
    "Robustness and Testing Status",
    "Limitations",
    "Future Work",
    "Final Submission Checklist",
]

REQUIRED_MENTIONS = [
    "submission.csv",
    "report.pdf",
    "DATA_DESCRIPTION.md",
    "CLAUDE.md",
    "Do the data analysis.",
    "award-b-submission",
]

FORBIDDEN_CLAIMS = [
    "guaranteed score",
    "hidden labels are used",
    "uses hidden labels",
    "hard-coded to Task A",
    "hardcoded to Task A",
    "finished final optimization",
]


def check_readme() -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    if not README_PATH.exists():
        errors.append(f"Missing README: {README_PATH}")
        text = ""
    else:
        text = README_PATH.read_text(encoding="utf-8", errors="replace")
    lower = text.lower()

    missing_sections = [section for section in REQUIRED_SECTIONS if f"## {section}" not in text]
    if missing_sections:
        errors.append("Missing sections: " + ", ".join(missing_sections))

    missing_mentions = [mention for mention in REQUIRED_MENTIONS if mention not in text]
    if missing_mentions:
        errors.append("Missing required mentions: " + ", ".join(missing_mentions))

    if "no local gpu" not in lower and "cpu-friendly" not in lower:
        errors.append("README must mention no local GPU or CPU-friendly constraints.")

    forbidden_found = [claim for claim in FORBIDDEN_CLAIMS if claim in lower]
    if forbidden_found:
        errors.append("Forbidden claims found: " + ", ".join(forbidden_found))

    if "[RegisteredTeamName]" not in text or "award_b_first_notebook_cell.md" not in text:
        warnings.append("README should mention first-cell placeholders and/or the notebook-cell template.")

    status = "pass" if not errors and not warnings else "warning" if not errors else "fail"
    return {"status": status, "errors": errors, "warnings": warnings, "readme_path": str(README_PATH)}


def main() -> int:
    result = check_readme()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "readme_quality_check.json"
    md_path = REPORTS_DIR / "readme_quality_check.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        "# README Quality Check",
        "",
        f"Status: `{result['status']}`",
        f"README path: `{result['readme_path']}`",
        "",
        "## Errors",
        "",
    ]
    lines.extend(f"- {item}" for item in result["errors"]) if result["errors"] else lines.append("- None")
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {item}" for item in result["warnings"]) if result["warnings"] else lines.append("- None")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"README quality status: {result['status']}")
    for item in result["errors"]:
        print(f"Error: {item}")
    for item in result["warnings"]:
        print(f"Warning: {item}")
    return 0 if result["status"] in {"pass", "warning"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
