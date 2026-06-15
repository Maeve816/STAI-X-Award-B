"""Check the Award B notebook first-cell template."""

from __future__ import annotations

import json
import re
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = WORKSPACE_ROOT / "templates" / "award_b_first_notebook_cell.md"
REPORTS_DIR = WORKSPACE_ROOT / "reports"

REQUIRED_FIELDS = [
    "Team info",
    "Legal name",
    "Affiliation",
    "Institutional email",
    "Kaggle username",
    "Registered team name",
    "GitHub repository",
    "Agent Design and Architecture",
    "Brain / LLM",
    "Memory",
    "Planning",
    "Action",
    "Execution",
    "Observation",
]

REQUIRED_PLACEHOLDERS = [
    "[Name 1]",
    "[Name 2]",
    "[Name 3]",
    "[Name 4]",
    "[University / Company / Independent]",
    "[email]",
    "[kaggle_user]",
    "[RegisteredTeamName]",
    "[org]",
    "[repo]",
]


def check_first_cell() -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    if not TEMPLATE_PATH.exists():
        errors.append(f"Missing template: {TEMPLATE_PATH}")
        text = ""
    else:
        text = TEMPLATE_PATH.read_text(encoding="utf-8", errors="replace")

    if not text.startswith("## Award B Submission"):
        errors.append("Template must start exactly with `## Award B Submission`.")

    missing_fields = [field for field in REQUIRED_FIELDS if field not in text]
    if missing_fields:
        errors.append("Missing required fields: " + ", ".join(missing_fields))

    missing_placeholders = [placeholder for placeholder in REQUIRED_PLACEHOLDERS if placeholder not in text]
    if missing_placeholders:
        errors.append("Missing placeholders: " + ", ".join(missing_placeholders))

    if re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", text):
        errors.append("Template appears to contain a real email address.")
    if "https://github.com/[org]/[repo]" not in text:
        errors.append("GitHub URL must remain a placeholder.")
    if "[Name 1]" not in text or "[RegisteredTeamName]" not in text:
        errors.append("Team identity fields must remain placeholders.")

    bracket_count = text.count("[")
    if bracket_count < 12:
        warnings.append("Unexpectedly few bracket placeholders found.")

    status = "pass" if not errors and not warnings else "warning" if not errors else "fail"
    return {
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "template_path": str(TEMPLATE_PATH),
        "placeholders_remain": not errors,
    }


def main() -> int:
    result = check_first_cell()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "first_cell_quality_check.json"
    md_path = REPORTS_DIR / "first_cell_quality_check.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        "# Award B First-Cell Quality Check",
        "",
        f"Status: `{result['status']}`",
        f"Template path: `{result['template_path']}`",
        f"Placeholders remain: `{result['placeholders_remain']}`",
        "",
        "## Errors",
        "",
    ]
    lines.extend(f"- {item}" for item in result["errors"]) if result["errors"] else lines.append("- None")
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {item}" for item in result["warnings"]) if result["warnings"] else lines.append("- None")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"First-cell quality status: {result['status']}")
    for item in result["errors"]:
        print(f"Error: {item}")
    for item in result["warnings"]:
        print(f"Warning: {item}")
    return 0 if result["status"] in {"pass", "warning"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
