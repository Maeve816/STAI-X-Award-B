"""Run synthetic hidden-dataset stress tests for the Award B pipeline."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = WORKSPACE_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.synthetic_data import generate_all_synthetic_datasets, write_plan  # noqa: E402
from src.report_quality import check_report_quality  # noqa: E402


RESULT_COLUMNS = [
    "case_id",
    "status",
    "generated_data_dir",
    "output_dir",
    "row_id_expected",
    "row_id_inferred",
    "target_expected",
    "target_inferred",
    "time_expected",
    "time_inferred",
    "entity_expected",
    "entity_inferred",
    "category_expected",
    "category_inferred",
    "submission_exists",
    "report_pdf_exists",
    "report_pdf_size_bytes",
    "report_md_exists",
    "report_context_exists",
    "report_quality_status",
    "report_quality_warnings",
    "panel_history_enabled",
    "panel_history_safety_status",
    "validation_target_used",
    "feature_set_selected",
    "validation_strategy",
    "expected_validation_strategy",
    "primary_fold_count",
    "diagnostic_fold_count",
    "metric_expected",
    "metric_inferred",
    "block_column_expected",
    "block_column_inferred",
    "tie_breaker_applied",
    "validation_report_section_exists",
    "model_mode",
    "selected_model",
    "panel_history_validation_delta_if_available",
    "report_mentions_panel_history",
    "row_count_ok",
    "exact_two_columns",
    "finite_predictions",
    "duplicate_row_ids",
    "nan_count",
    "inf_count",
    "negative_count",
    "model_selected",
    "warnings_count",
    "fatal_error",
    "runtime_seconds",
    "notes",
]


def _resolve(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    repo_candidate = REPO_ROOT / path
    if repo_candidate.exists() or path.parts[:1] == ("award_b_workspace",):
        return repo_candidate
    return WORKSPACE_ROOT / path


def _load_plan(plan_path: Path) -> list[dict[str, Any]]:
    if not plan_path.exists():
        write_plan(plan_path)
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    return data.get("cases", data if isinstance(data, list) else [])


def _find_sample_submission(case_dir: Path, schema: dict[str, Any]) -> Path | None:
    rel = schema.get("sample_submission_path")
    if rel and (case_dir / rel).exists():
        return case_dir / rel
    candidates = sorted(case_dir.rglob("*submission*.csv"))
    return candidates[0] if candidates else None


def _list_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    return str(value)


def _expected_list(record: dict[str, Any], key: str) -> list[str]:
    value = record.get(key)
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if item is not None]
    return [str(value)]


def _matches_expected_list(inferred: list[str], expected: list[str]) -> bool:
    if not expected:
        return len(inferred) == 0
    return all(item in inferred for item in expected)


def _validate_case_outputs(case_dir: Path, output_dir: Path, record: dict[str, Any], fatal_error: str | None, runtime_seconds: float) -> dict[str, Any]:
    summary_path = output_dir / "analysis_summary.json"
    schema_path = output_dir / "schema_inference.json"
    submission_path = output_dir / "submission.csv"
    report_pdf_path = output_dir / "report.pdf"
    report_md_path = output_dir / "report.md"
    report_context_path = output_dir / "report_context.json"

    summary: dict[str, Any] = {}
    schema: dict[str, Any] = {}
    notes: list[str] = []
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    elif fatal_error is None:
        notes.append("analysis_summary.json missing")
    if schema_path.exists():
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    elif fatal_error is None:
        notes.append("schema_inference.json missing")

    row_id_inferred = schema.get("row_id_column") or summary.get("schema", {}).get("row_id_column")
    target_inferred = schema.get("target_column") or summary.get("schema", {}).get("target_column")
    time_inferred = schema.get("time_column") or summary.get("schema", {}).get("time_column")
    entity_inferred = schema.get("entity_columns") or summary.get("schema", {}).get("entity_columns") or []
    category_inferred = schema.get("category_columns") or summary.get("schema", {}).get("category_columns") or []

    sample_path = _find_sample_submission(case_dir, schema)
    row_count_ok = False
    exact_two_columns = False
    finite_predictions = False
    duplicate_row_ids = -1
    nan_count = -1
    inf_count = -1
    negative_count = -1

    if submission_path.exists():
        try:
            sub = pd.read_csv(submission_path)
            exact_two_columns = sub.shape[1] == 2
            if sample_path and sample_path.exists():
                sample = pd.read_csv(sample_path)
                row_count_ok = len(sub) == len(sample)
                if row_id_inferred in sample.columns and row_id_inferred in sub.columns:
                    if not sub[row_id_inferred].equals(sample[row_id_inferred]):
                        notes.append("row ID order mismatch")
            if exact_two_columns:
                row_col = sub.columns[0]
                pred_col = sub.columns[1]
                duplicate_row_ids = int(sub[row_col].duplicated().sum())
                numeric = pd.to_numeric(sub[pred_col], errors="coerce")
                nan_count = int(numeric.isna().sum())
                finite_mask = np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
                inf_count = int((~finite_mask & numeric.notna().to_numpy()).sum())
                finite_predictions = bool(finite_mask.all())
                negative_count = int((numeric.dropna() < 0).sum())
            else:
                notes.append("submission does not have exactly two columns")
        except Exception as exc:
            notes.append(f"submission read/validation error: {exc}")
    else:
        notes.append("submission.csv missing")

    if not report_pdf_path.exists():
        notes.append("report.pdf missing")
    if not report_md_path.exists():
        notes.append("report.md missing")
    if not report_context_path.exists():
        notes.append("report_context.json missing")

    report_quality = check_report_quality(report_pdf_path, report_md_path, report_context_path)
    report_pdf_size = int(report_pdf_path.stat().st_size) if report_pdf_path.exists() else 0
    if report_quality["status"] == "fail":
        notes.extend(report_quality.get("errors", []))
    elif report_quality["status"] == "warning":
        notes.extend(report_quality.get("warnings", []))

    row_id_ok = row_id_inferred == record.get("expected_row_id")
    target_ok = target_inferred == record.get("expected_target")
    time_expected = record.get("expected_time")
    time_ok = (time_inferred == time_expected) if time_expected else time_inferred in {None, ""}
    entity_expected = _expected_list(record, "expected_entity")
    category_expected = _expected_list(record, "expected_category")
    entity_ok = _matches_expected_list(entity_inferred, entity_expected)
    category_ok = _matches_expected_list(category_inferred, category_expected)
    nonnegative_ok = True
    if record.get("target_nonnegative", True) and negative_count > 0:
        nonnegative_ok = False
        notes.append("negative predictions for nonnegative target")

    panel_diag_path = output_dir / "panel_history_diagnostics.json"
    feature_diag_path = output_dir / "feature_diagnostics.json"
    model_selection_path = output_dir / "model_selection.json"
    validation_summary_path = output_dir / "validation_results_summary.json"
    validation_metric_path = output_dir / "validation_metric_diagnostics.json"
    validation_plan_path = output_dir / "validation_plan.json"
    panel_diag: dict[str, Any] = {}
    feature_diag: dict[str, Any] = {}
    model_selection: dict[str, Any] = {}
    validation_summary: dict[str, Any] = {}
    validation_metric: dict[str, Any] = {}
    validation_plan: dict[str, Any] = {}
    if panel_diag_path.exists():
        panel_diag = json.loads(panel_diag_path.read_text(encoding="utf-8"))
    if feature_diag_path.exists():
        feature_diag = json.loads(feature_diag_path.read_text(encoding="utf-8"))
    if model_selection_path.exists():
        model_selection = json.loads(model_selection_path.read_text(encoding="utf-8"))
    if validation_summary_path.exists():
        validation_summary = json.loads(validation_summary_path.read_text(encoding="utf-8"))
    if validation_metric_path.exists():
        validation_metric = json.loads(validation_metric_path.read_text(encoding="utf-8"))
    if validation_plan_path.exists():
        validation_plan = json.loads(validation_plan_path.read_text(encoding="utf-8"))
    panel_history_enabled = bool(summary.get("panel_history_enabled") or panel_diag.get("enabled"))
    panel_safety = (
        summary.get("panel_history_safety_status")
        or (panel_diag.get("safety_audit") or {}).get("status")
        or (panel_diag.get("fold_validation") or {}).get("safety_audit", {}).get("status")
        or ("not_applicable" if not panel_history_enabled else "")
    )
    validation_target_used = bool(
        (panel_diag.get("safety_audit") or {}).get("validation_target_used", False)
        or (panel_diag.get("fold_validation") or {}).get("validation_target_used", False)
    )
    feature_set_selected = summary.get("selected_feature_set") or model_selection.get("selected_feature_set") or feature_diag.get("selected_feature_set")
    validation_strategy = summary.get("validation_strategy") or model_selection.get("validation_strategy")
    primary_fold_count = int(summary.get("primary_validation_folds") or validation_summary.get("n_primary_folds") or len(validation_plan.get("primary_fold_ids") or []))
    diagnostic_fold_count = int(summary.get("diagnostic_validation_folds") or validation_summary.get("n_diagnostic_folds") or len(validation_plan.get("diagnostic_fold_ids") or []))
    metric_info = validation_metric.get("metric_info") or {}
    metric_inferred = summary.get("selected_metric") or model_selection.get("selected_metric") or validation_summary.get("selected_metric") or metric_info.get("metric_name")
    block_column_inferred = metric_info.get("block_column")
    tie_breaker_applied = bool(summary.get("tie_breaker_applied") or model_selection.get("tie_breaker_applied") or validation_summary.get("tie_breaker_applied"))
    model_mode = summary.get("model_mode") or model_selection.get("model_mode")
    report_mentions_panel_history = False
    validation_report_section_exists = False
    if report_md_path.exists():
        report_text = report_md_path.read_text(encoding="utf-8", errors="replace").lower()
        report_mentions_panel_history = "panel target-history" in report_text
        validation_report_section_exists = "validation design" in report_text and str(validation_strategy).lower() in report_text
    expected_panel = record.get("expect_panel_history_enabled")
    if expected_panel is True and not panel_history_enabled:
        notes.append("panel history expected but not enabled")
    if expected_panel is False and panel_history_enabled:
        notes.append("panel history enabled unexpectedly")
    if validation_target_used:
        notes.append("panel history validation target leakage detected")
    expected_strategy = record.get("expected_validation_strategy")
    strategy_ok = True
    if expected_strategy and validation_strategy != expected_strategy:
        strategy_ok = False
        notes.append(f"validation strategy expected {expected_strategy} inferred {validation_strategy}")
    expected_metric = record.get("expected_metric")
    metric_ok = True
    if expected_metric and metric_inferred != expected_metric:
        metric_ok = False
        notes.append(f"metric expected {expected_metric} inferred {metric_inferred}")
    expected_block = record.get("expected_block_column")
    block_ok = True
    if expected_block and block_column_inferred != expected_block:
        block_ok = False
        notes.append(f"block column expected {expected_block} inferred {block_column_inferred}")
    tie_ok = True
    if record.get("expect_tie_breaker") and not tie_breaker_applied:
        tie_ok = False
        notes.append("tie-breaker was expected but not recorded")
    if not validation_report_section_exists:
        notes.append("validation report section missing or does not mention strategy")

    validation_checks = [
        fatal_error is None,
        submission_path.exists(),
        report_pdf_path.exists(),
        report_md_path.exists(),
        report_context_path.exists(),
        report_quality["status"] in {"pass", "warning"},
        summary_path.exists(),
        schema_path.exists(),
        row_count_ok,
        exact_two_columns,
        finite_predictions,
        duplicate_row_ids == 0,
        nan_count == 0,
        inf_count == 0,
        row_id_ok,
        target_ok,
        time_ok,
        entity_ok,
        category_ok,
        nonnegative_ok,
        not validation_target_used,
        expected_panel is None or bool(panel_history_enabled) == bool(expected_panel),
        strategy_ok,
        metric_ok,
        block_ok,
        tie_ok,
        primary_fold_count > 0 or validation_strategy == "none",
        validation_report_section_exists,
    ]
    if not row_id_ok:
        notes.append(f"row ID expected {record.get('expected_row_id')} inferred {row_id_inferred}")
    if not target_ok:
        notes.append(f"target expected {record.get('expected_target')} inferred {target_inferred}")
    if not time_ok:
        notes.append(f"time expected {time_expected} inferred {time_inferred}")
    if not entity_ok:
        notes.append(f"entity expected {entity_expected} inferred {entity_inferred}")
    if not category_ok:
        notes.append(f"category expected {category_expected} inferred {category_inferred}")

    status = "pass" if all(validation_checks) else "fail"
    return {
        "case_id": record["case_id"],
        "status": status,
        "generated_data_dir": str(case_dir),
        "output_dir": str(output_dir),
        "row_id_expected": record.get("expected_row_id"),
        "row_id_inferred": row_id_inferred,
        "target_expected": record.get("expected_target"),
        "target_inferred": target_inferred,
        "time_expected": time_expected,
        "time_inferred": time_inferred,
        "entity_expected": _list_to_text(entity_expected),
        "entity_inferred": _list_to_text(entity_inferred),
        "category_expected": _list_to_text(category_expected),
        "category_inferred": _list_to_text(category_inferred),
        "submission_exists": submission_path.exists(),
        "report_pdf_exists": report_pdf_path.exists(),
        "report_pdf_size_bytes": report_pdf_size,
        "report_md_exists": report_md_path.exists(),
        "report_context_exists": report_context_path.exists(),
        "report_quality_status": report_quality["status"],
        "report_quality_warnings": "; ".join(report_quality.get("warnings", []) + report_quality.get("errors", [])),
        "panel_history_enabled": panel_history_enabled,
        "panel_history_safety_status": panel_safety,
        "validation_target_used": validation_target_used,
        "feature_set_selected": feature_set_selected,
        "validation_strategy": validation_strategy,
        "expected_validation_strategy": record.get("expected_validation_strategy"),
        "primary_fold_count": primary_fold_count,
        "diagnostic_fold_count": diagnostic_fold_count,
        "metric_expected": record.get("expected_metric"),
        "metric_inferred": metric_inferred,
        "block_column_expected": record.get("expected_block_column"),
        "block_column_inferred": block_column_inferred,
        "tie_breaker_applied": tie_breaker_applied,
        "validation_report_section_exists": validation_report_section_exists,
        "model_mode": model_mode,
        "selected_model": summary.get("selected_model"),
        "panel_history_validation_delta_if_available": "",
        "report_mentions_panel_history": report_mentions_panel_history,
        "row_count_ok": row_count_ok,
        "exact_two_columns": exact_two_columns,
        "finite_predictions": finite_predictions,
        "duplicate_row_ids": duplicate_row_ids,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "negative_count": negative_count,
        "model_selected": summary.get("selected_model"),
        "warnings_count": len(summary.get("warnings", [])),
        "fatal_error": fatal_error or "",
        "runtime_seconds": round(runtime_seconds, 3),
        "notes": "; ".join(notes),
    }


def _scan_task_a_hardcoding() -> dict[str, Any]:
    suspicious = ["dose_sys_train", "rate_per_10000_ed_visits", "overdose_category"]
    findings: list[str] = []
    roots = [WORKSPACE_ROOT / "src", WORKSPACE_ROOT / "scripts"]
    allowed_files = {"reviewer_checklist.py", "synthetic_data.py", "run_synthetic_stress_tests.py", "check_agent_workflow.py"}
    for root in roots:
        for path in root.rglob("*.py"):
            if path.name in allowed_files:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for token in suspicious:
                if token in text:
                    findings.append(f"{path.relative_to(WORKSPACE_ROOT)} contains `{token}`")
    return {"status": "pass" if not findings else "fail", "findings": findings}


def _write_summary(results: list[dict[str, Any]], hardcoding: dict[str, Any], reports_dir: Path) -> None:
    pass_count = sum(1 for item in results if item["status"] == "pass")
    fail_count = sum(1 for item in results if item["status"] == "fail")
    warning_count = sum(1 for item in results if item["status"] == "warning")

    lines = [
        "# Synthetic Stress Test Summary",
        "",
        f"Cases run: {len(results)}",
        f"Passed: {pass_count}",
        f"Warnings: {warning_count}",
        f"Failed: {fail_count}",
        f"Task A hardcoding scan: {hardcoding['status']}",
        "",
        "| Case | Status | Report | Validation | Metric | Panel History | Safety | Row ID | Target | Time | Entity | Category | Notes |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for item in results:
        lines.append(
            "| {case_id} | {status} | {report_quality_status} | {validation_strategy} | {metric_inferred} | {panel_history_enabled} | {panel_history_safety_status} | {row_id_inferred} | {target_inferred} | {time_inferred} | {entity_inferred} | {category_inferred} | {notes} |".format(
                **{key: str(value).replace("|", "/") for key, value in item.items()}
            )
        )
    if hardcoding["findings"]:
        lines.extend(["", "## Hardcoding Findings"])
        lines.extend(f"- {finding}" for finding in hardcoding["findings"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "synthetic_stress_test_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_stress_tests(args: argparse.Namespace) -> int:
    generated_dir = _resolve(args.generated_dir)
    output_dir = _resolve(args.output_dir)
    reports_dir = _resolve(args.reports_dir)
    plan_path = _resolve(args.plan_path)

    if args.generate:
        generate_all_synthetic_datasets(generated_dir, seed=args.seed)
        write_plan(plan_path)
    elif not generated_dir.exists():
        generate_all_synthetic_datasets(generated_dir, seed=args.seed)
        write_plan(plan_path)

    records = _load_plan(plan_path)
    selected = set(args.case_id or [])
    if selected:
        records = [record for record in records if record["case_id"] in selected]

    run_script = WORKSPACE_ROOT / "scripts" / "run_award_b.py"
    results: list[dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    for record in records:
        case_id = record["case_id"]
        case_dir = generated_dir / case_id
        case_output = output_dir / case_id
        if case_output.exists():
            shutil.rmtree(case_output)
        case_output.mkdir(parents=True, exist_ok=True)

        command = [
            sys.executable,
            str(run_script),
            "--data-dir",
            str(case_dir),
            "--output-dir",
            str(case_output),
            "--quick",
            "--max-validation-folds",
            "2",
            "--invoke-chatgpt-subagent-test",
        ]
        start = time.perf_counter()
        fatal_error = None
        try:
            completed = subprocess.run(command, cwd=REPO_ROOT, text=True, capture_output=True, timeout=args.timeout_seconds)
            (case_output / "runner_stdout.txt").write_text(completed.stdout, encoding="utf-8")
            (case_output / "runner_stderr.txt").write_text(completed.stderr, encoding="utf-8")
            if completed.returncode != 0:
                fatal_error = f"run_award_b.py exited with {completed.returncode}"
        except Exception as exc:
            fatal_error = str(exc)
        runtime_seconds = time.perf_counter() - start
        result = _validate_case_outputs(case_dir, case_output, record, fatal_error, runtime_seconds)
        results.append(result)
        print(f"{case_id}: {result['status']} ({result['runtime_seconds']}s)")
        if result["notes"]:
            print(f"  {result['notes']}")

    hardcoding = _scan_task_a_hardcoding()
    if hardcoding["status"] != "pass":
        print("Task A hardcoding scan failed:")
        for finding in hardcoding["findings"]:
            print(f" - {finding}")

    results_df = pd.DataFrame(results, columns=RESULT_COLUMNS)
    results_df.to_csv(reports_dir / "synthetic_stress_test_results.csv", index=False)
    (reports_dir / "synthetic_stress_test_results.json").write_text(json.dumps({"results": results, "hardcoding_scan": hardcoding}, indent=2), encoding="utf-8")
    _write_summary(results, hardcoding, reports_dir)

    failed = [item for item in results if item["status"] == "fail"]
    print(f"Cases generated/run: {len(results)}")
    print(f"Passed: {sum(1 for item in results if item['status'] == 'pass')}")
    print(f"Failed: {len(failed)}")
    print(f"Reports directory: {reports_dir}")
    return 1 if failed or hardcoding["status"] != "pass" else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Award B synthetic hidden-dataset stress tests.")
    parser.add_argument("--generate", action="store_true", help="Generate synthetic datasets before running.")
    parser.add_argument("--quick", action="store_true", help="Retained for compatibility; stress cases are already small.")
    parser.add_argument("--generated-dir", default="award_b_workspace/stress_tests/generated", help="Directory containing/generated synthetic datasets.")
    parser.add_argument("--output-dir", default="award_b_workspace/stress_tests/outputs", help="Directory for per-case pipeline outputs.")
    parser.add_argument("--reports-dir", default="award_b_workspace/stress_tests/reports", help="Directory for aggregate stress reports.")
    parser.add_argument("--plan-path", default="award_b_workspace/stress_tests/configs/synthetic_stress_test_plan.json", help="Stress test plan JSON.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--timeout-seconds", type=int, default=180, help="Per-case timeout.")
    parser.add_argument("--case-id", action="append", help="Optional case ID to run; may be repeated.")
    args = parser.parse_args()
    return run_stress_tests(args)


if __name__ == "__main__":
    raise SystemExit(main())
