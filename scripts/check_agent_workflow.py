"""Validate the Award B agent instruction workflow architecture."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = WORKSPACE_ROOT / "config" / "workflow_manifest.json"
CLAUDE_PATH = WORKSPACE_ROOT / "CLAUDE.md"
INSTRUCTIONS_DIR = WORKSPACE_ROOT / "agent_instructions"
REPORTS_DIR = WORKSPACE_ROOT / "reports"

SUSPICIOUS_TERMS = [
    "overdose",
    "jurisdiction",
    "rate_per_10000_ed_visits",
    "all_drugs",
    "all_opioids",
    "all_stimulants"
]

ALLOWED_NEGATIVE_CONTEXT = [
    "do not assume overdose-specific",
    "not assume overdose-specific",
    "rather than an overdose-specific"
]


def _word_count(path: Path) -> int:
    text = path.read_text(encoding="utf-8", errors="replace")
    return len(re.findall(r"\b\w+\b", text))


def _load_manifest(errors: list[str]) -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        errors.append(f"Missing manifest: {MANIFEST_PATH}")
        return {}
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Could not parse manifest: {exc}")
        return {}


def _scan_suspicious(path: Path) -> list[str]:
    findings: list[str] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for line_no, line in enumerate(text.splitlines(), start=1):
        lower = line.lower()
        for term in SUSPICIOUS_TERMS:
            if term in lower and not any(allowed in lower for allowed in ALLOWED_NEGATIVE_CONTEXT):
                findings.append(f"{path.relative_to(WORKSPACE_ROOT)}:{line_no}: `{term}`")
    return findings


def check_workflow() -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    manifest = _load_manifest(errors)
    stages = manifest.get("stages") or []

    if not CLAUDE_PATH.exists():
        errors.append("Missing CLAUDE.md.")
    else:
        claude_text = CLAUDE_PATH.read_text(encoding="utf-8", errors="replace")
        for required in [
            "scripts/run_award_b.py",
            "submission.csv",
            "report.pdf",
            "DATA_DESCRIPTION.md",
            "agent_instructions/",
            "workflow_manifest.json"
        ]:
            if required not in claude_text:
                errors.append(f"CLAUDE.md does not reference `{required}`.")
        claude_words = _word_count(CLAUDE_PATH)
        if claude_words > 1800:
            errors.append(f"CLAUDE.md is too long: {claude_words} words.")
        elif claude_words > 1400:
            warnings.append(f"CLAUDE.md is longer than preferred: {claude_words} words.")

    if not INSTRUCTIONS_DIR.exists():
        errors.append("Missing agent_instructions/ directory.")

    for stage in stages:
        stage_id = stage.get("id", "<missing id>")
        status = stage.get("status", "current")
        instruction = stage.get("instruction")
        fallback = stage.get("fallback")
        outputs = stage.get("outputs") or []
        if not instruction:
            errors.append(f"{stage_id}: missing instruction path.")
            continue
        instruction_path = WORKSPACE_ROOT / instruction
        if not instruction_path.exists():
            errors.append(f"{stage_id}: missing instruction file {instruction}.")
        else:
            words = _word_count(instruction_path)
            if words == 0:
                errors.append(f"{stage_id}: instruction file is empty.")
            elif words > 2000:
                errors.append(f"{stage_id}: instruction file exceeds 2000 words ({words}).")
            elif words > 1200:
                warnings.append(f"{stage_id}: instruction file exceeds 1200 words ({words}).")
        if not fallback:
            errors.append(f"{stage_id}: missing fallback.")
        if not outputs or not all(isinstance(item, str) and item.strip() for item in outputs):
            errors.append(f"{stage_id}: outputs must be non-empty strings.")
        for code_path in stage.get("primary_code") or []:
            candidate = WORKSPACE_ROOT / code_path
            if status != "planned" and not candidate.exists():
                errors.append(f"{stage_id}: missing primary code file {code_path}.")

    scanned_files = []
    if CLAUDE_PATH.exists():
        scanned_files.append(CLAUDE_PATH)
    if INSTRUCTIONS_DIR.exists():
        scanned_files.extend(path for path in INSTRUCTIONS_DIR.glob("*.md") if path.name != "README.md")
    suspicious = []
    for path in scanned_files:
        suspicious.extend(_scan_suspicious(path))
    if suspicious:
        errors.append("Suspicious local-domain terms found in official instruction files: " + "; ".join(suspicious))

    if not stages:
        errors.append("Manifest has no stages.")
    required_stage_ids = {f"{i:02d}" for i in range(13)}
    present_prefixes = {str(stage.get("id", ""))[:2] for stage in stages}
    missing_prefixes = sorted(required_stage_ids - present_prefixes)
    if missing_prefixes:
        errors.append("Manifest missing stage prefixes: " + ", ".join(missing_prefixes))

    status = "pass" if not errors and not warnings else "warning" if not errors else "fail"
    return {
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "manifest_path": str(MANIFEST_PATH),
        "claude_path": str(CLAUDE_PATH),
        "stage_count": len(stages),
        "instruction_file_count": len(list(INSTRUCTIONS_DIR.glob("*.md"))) - (1 if (INSTRUCTIONS_DIR / "README.md").exists() else 0) if INSTRUCTIONS_DIR.exists() else 0,
        "claude_word_count": _word_count(CLAUDE_PATH) if CLAUDE_PATH.exists() else None
    }


def main() -> int:
    result = check_workflow()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "agent_workflow_check.json"
    md_path = REPORTS_DIR / "agent_workflow_check.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        "# Agent Workflow Check",
        "",
        f"Status: `{result['status']}`",
        f"Manifest: `{result['manifest_path']}`",
        f"Stage count: `{result['stage_count']}`",
        f"Instruction file count: `{result['instruction_file_count']}`",
        f"CLAUDE.md word count: `{result['claude_word_count']}`",
        "",
        "## Errors",
        ""
    ]
    lines.extend(f"- {item}" for item in result["errors"]) if result["errors"] else lines.append("- None")
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {item}" for item in result["warnings"]) if result["warnings"] else lines.append("- None")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Agent workflow status: {result['status']}")
    print(f"CLAUDE.md word count: {result['claude_word_count']}")
    print(f"Stage instruction files: {result['instruction_file_count']}")
    for error in result["errors"]:
        print(f"Error: {error}")
    for warning in result["warnings"]:
        print(f"Warning: {warning}")
    return 0 if result["status"] in {"pass", "warning"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
