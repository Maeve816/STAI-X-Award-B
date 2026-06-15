"""Run an official-style Award B demo in a temporary root using synthetic data."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = WORKSPACE_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.report_quality import check_report_quality  # noqa: E402
from src.synthetic_data import generate_synthetic_case, get_synthetic_cases  # noqa: E402


def main() -> int:
    summary_dir = WORKSPACE_ROOT / "reports" / "official_style_synthetic_demo"
    summary_dir.mkdir(parents=True, exist_ok=True)
    case = next(item for item in get_synthetic_cases() if item.case_id == "case_01_renamed_columns")
    with tempfile.TemporaryDirectory(prefix="award_b_official_demo_") as temp_name:
        temp_root = Path(temp_name)
        generated_root = temp_root / "generated"
        case_dir = generate_synthetic_case(case, generated_root, seed=42)
        data_dir = temp_root / "data"
        shutil.copytree(case_dir, data_dir)
        run_script = WORKSPACE_ROOT / "scripts" / "run_award_b.py"
        command = [
            sys.executable,
            str(run_script),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(temp_root),
            "--quick",
            "--invoke-chatgpt-subagent-test",
        ]
        completed = subprocess.run(command, cwd=REPO_ROOT, text=True, capture_output=True, timeout=180)
        stdout_path = summary_dir / "runner_stdout.txt"
        stderr_path = summary_dir / "runner_stderr.txt"
        stdout_path.write_text(completed.stdout, encoding="utf-8")
        stderr_path.write_text(completed.stderr, encoding="utf-8")

        submission_path = temp_root / "submission.csv"
        report_pdf_path = temp_root / "report.pdf"
        report_md_path = temp_root / "report.md"
        report_context_path = temp_root / "report_context.json"
        quality = check_report_quality(report_pdf_path, report_md_path, report_context_path)
        status = "pass" if completed.returncode == 0 and submission_path.exists() and quality["status"] in {"pass", "warning"} else "fail"
        summary = {
            "status": status,
            "returncode": completed.returncode,
            "temp_root": str(temp_root),
            "submission_exists": submission_path.exists(),
            "report_pdf_exists": report_pdf_path.exists(),
            "report_md_exists": report_md_path.exists(),
            "report_context_exists": report_context_path.exists(),
            "report_quality": quality,
            "actual_repo_root_submission_exists": (REPO_ROOT / "submission.csv").exists(),
            "actual_repo_root_report_exists": (REPO_ROOT / "report.pdf").exists(),
        }
        (summary_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        lines = [
            "# Official-Style Synthetic Demo Summary",
            "",
            f"Status: `{status}`",
            f"Return code: `{completed.returncode}`",
            f"Temporary root: `{temp_root}`",
            f"Submission exists in temp root: `{submission_path.exists()}`",
            f"Report PDF exists in temp root: `{report_pdf_path.exists()}`",
            f"Report quality status: `{quality['status']}`",
            f"Actual repo root submission exists: `{(REPO_ROOT / 'submission.csv').exists()}`",
            f"Actual repo root report exists: `{(REPO_ROOT / 'report.pdf').exists()}`",
        ]
        (summary_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Official-style synthetic demo status: {status}")
    print(f"Summary directory: {summary_dir}")
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
