"""Production-oriented markdown and PDF report generation for Award B."""

from __future__ import annotations

import platform
import sys
import textwrap
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .utils import ensure_dir, to_jsonable, write_json


REPORT_SECTIONS = [
    "1. Executive Summary",
    "2. Dataset Overview",
    "3. Task and Schema Inference",
    "4. Data Quality and Leakage Checks",
    "5. Validation Design",
    "6. Feature Engineering",
    "7. Models Tested",
    "8. Final Model Selection",
    "9. Submission Checks",
    "10. Limitations and Risks",
    "11. Reproducibility Notes",
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _safe_join(value: Any) -> str:
    items = [str(item) for item in _as_list(value) if item not in {None, ""}]
    return ", ".join(items) if items else "none"


def _fmt_num(value: Any, digits: int = 3) -> str:
    """Format a number for display: ints stay ints, floats are rounded to a readable width."""
    if value is None or value == "":
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value:  # NaN
            return "n/a"
        if value.is_integer():
            return str(int(value))
        magnitude = abs(value)
        if magnitude >= 100:
            return f"{value:.1f}"
        if magnitude >= 1:
            return f"{round(value, digits):.{digits}f}".rstrip("0").rstrip(".")
        return f"{round(value, digits + 1):.{digits + 1}f}".rstrip("0").rstrip(".")
    try:
        return _fmt_num(float(value), digits)
    except (TypeError, ValueError):
        return str(value)


def _fmt_list(value: Any, max_items: int = 8) -> str:
    """Join a list for prose, truncating long lists with a trailing count."""
    items = [str(item) for item in _as_list(value) if item not in {None, ""}]
    if not items:
        return "none"
    if len(items) <= max_items:
        return ", ".join(items)
    return f"{', '.join(items[:max_items])} (+{len(items) - max_items} more)"


def _fmt_confidence(conf: dict[str, Any] | None) -> str:
    """Render a confidence dict as readable prose instead of raw JSON."""
    if not conf:
        return "not scored"
    return ", ".join(f"{key} {_fmt_num(val)}" for key, val in conf.items())


def _round_records(records: list[dict[str, Any]], numeric_keys: list[str], digits: int = 3) -> list[dict[str, Any]]:
    """Return display copies of table records with selected numeric columns rounded."""
    rounded: list[dict[str, Any]] = []
    for record in records:
        new_record = dict(record)
        for key in numeric_keys:
            if key in new_record and new_record[key] not in (None, ""):
                new_record[key] = _fmt_num(new_record[key], digits)
        rounded.append(new_record)
    return rounded


def _is_selected_summary_record(record: dict[str, Any]) -> bool:
    return str(record.get("status", "")).lower() == "selected"


def _is_pipeline_note_record(record: dict[str, Any]) -> bool:
    return str(record.get("model", "")) in {"optuna_tuning"}


def _is_truthy_selected(value: Any) -> bool:
    return value is True or str(value).strip().lower() in {"true", "yes", "1"}


def _score_sort_value(record: dict[str, Any]) -> float:
    score = record.get("selected_metric")
    if score in (None, ""):
        score = record.get("validation_mae")
    try:
        return float(score)
    except (TypeError, ValueError):
        return float("inf")


def _model_diagnostic_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [record for record in records if not _is_selected_summary_record(record) and not _is_pipeline_note_record(record)]
    status_counts = Counter(str(record.get("status") or "unknown") for record in candidates)
    tested = [record for record in candidates if str(record.get("status", "")).lower() == "ok"]
    scored = [record for record in tested if _score_sort_value(record) != float("inf")]
    return {
        "diagnostic_rows": len(records),
        "candidate_rows": len(candidates),
        "tested_candidates": len(tested),
        "scored_candidates": len(scored),
        "skipped_candidates": status_counts.get("skipped", 0),
        "failed_candidates": status_counts.get("failed", 0),
        "tuned_candidates": sum(1 for record in tested if str(record.get("model", "")).endswith("_tuned")),
        "ensemble_candidates": sum(1 for record in tested if record.get("feature_set") == "ensemble"),
        "status_counts": dict(status_counts),
    }


def _tested_model_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tested = [
        record
        for record in records
        if str(record.get("status", "")).lower() == "ok"
        and not _is_selected_summary_record(record)
        and not _is_pipeline_note_record(record)
    ]
    return sorted(
        tested,
        key=lambda record: (
            0 if _is_truthy_selected(record.get("selected")) else 1,
            _score_sort_value(record),
            str(record.get("tier", "")),
            str(record.get("model", "")),
            str(record.get("feature_set", "")),
        ),
    )


def _skipped_failed_model_records(records: list[dict[str, Any]], max_rows: int = 20) -> list[dict[str, Any]]:
    rows = [
        record
        for record in records
        if str(record.get("status", "")).lower() in {"skipped", "failed"}
        and not _is_selected_summary_record(record)
        and not _is_pipeline_note_record(record)
    ]
    return rows[:max_rows]


def _model_summary_lines(models: dict[str, Any]) -> list[str]:
    diagnostics = models.get("diagnostics") or []
    summary = models.get("diagnostic_summary") or _model_diagnostic_summary(diagnostics)
    status_counts = summary.get("status_counts") or {}
    status_text = ", ".join(f"{key}={value}" for key, value in sorted(status_counts.items())) or "none"
    diagnostics_path = models.get("diagnostics_path") or "reports/model_diagnostics.csv"
    validation_path = models.get("validation_results_path") or "reports/validation_results.csv"
    return [
        f"- Evaluated candidates: `{summary.get('tested_candidates')}`; scored candidates: `{summary.get('scored_candidates')}`",
        f"- Candidate diagnostics: `{summary.get('candidate_rows')}` candidate rows; status counts: `{status_text}`",
        f"- Tuned candidates evaluated: `{summary.get('tuned_candidates')}`; ensemble candidates evaluated: `{summary.get('ensemble_candidates')}`",
        f"- Full model diagnostics: `{diagnostics_path}`",
        f"- Fold-level validation rows: `{validation_path}`",
    ]


def _executive_narrative(context: dict[str, Any]) -> str:
    """Synthesize a short prose summary of the run from the report context."""
    task = context.get("task", {})
    models = context.get("models", {})
    submission = context.get("submission", {})
    validation = context.get("validation", {})
    data = context.get("data", {})
    warnings = context.get("warnings") or []
    summary = validation.get("results_summary") or models.get("validation_summary") or {}
    score = summary.get("selected_score")
    metric = str(task.get("metric") or validation.get("metric") or "MAE").upper()
    n_files = len(data.get("files") or [])
    model_counts = models.get("diagnostic_summary") or _model_diagnostic_summary(models.get("diagnostics") or [])
    n_models = model_counts.get("scored_candidates") or model_counts.get("tested_candidates") or len(models.get("diagnostics") or [])

    sentences = [
        f"This run inferred a {task.get('task_type')} task predicting "
        f"{task.get('target_column')} for {task.get('prediction_rows')} rows "
        f"across {n_files} discovered file(s)."
    ]
    if score is not None:
        sentences.append(
            f"Out of {n_models} candidate configuration(s) compared under a "
            f"{validation.get('strategy')} validation scheme, the pipeline selected "
            f"{models.get('selected_model')} (validation {metric} {_fmt_num(score)})."
        )
    else:
        sentences.append(
            f"Out of {n_models} candidate configuration(s) evaluated, the pipeline selected "
            f"{models.get('selected_model')} using conservative fallback logic."
        )
    passed = submission.get("status") == "pass"
    sentences.append(
        f"Submission checks {'passed' if passed else 'reported issues'}: "
        f"{submission.get('row_count')} rows in the required schema "
        f"({_fmt_list(submission.get('columns'), 4)}), with {len(warnings)} warning(s) recorded."
    )
    return " ".join(sentences)


def _table_records(tables: dict[str, Any], max_rows: int = 20) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for rel, meta in list(tables.items())[:max_rows]:
        shape = meta.get("shape") if isinstance(meta, dict) else None
        records.append(
            {
                "file": rel,
                "rows": shape[0] if shape and len(shape) > 0 else "",
                "cols": shape[1] if shape and len(shape) > 1 else "",
                "columns": ", ".join((meta.get("columns") or [])[:8]) if isinstance(meta, dict) else "",
            }
        )
    return records


def _missingness_summary(data_inspection: dict[str, Any], max_rows: int = 10) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rel, table in (data_inspection.get("tables") or {}).items():
        missing = table.get("missing_rates") or {}
        for column, rate in sorted(missing.items(), key=lambda item: float(item[1] or 0), reverse=True)[:3]:
            if float(rate or 0) > 0:
                rows.append({"file": rel, "column": column, "missing_rate": round(float(rate), 4)})
    return rows[:max_rows]


def _diagnostic_records(model_result: dict[str, Any]) -> list[dict[str, Any]]:
    diagnostics = model_result.get("diagnostics") or []
    records: list[dict[str, Any]] = []
    selected = model_result.get("selected_model")
    for item in diagnostics:
        if not isinstance(item, dict):
            continue
        records.append(
            {
                "model": item.get("model", ""),
                "feature_set": item.get("feature_set", ""),
                "prediction_key": item.get("prediction_key", ""),
                "tier": item.get("tier", ""),
                "status": item.get("status", ""),
                "validation_mae": item.get("validation_mae", ""),
                "selected_metric": item.get("selected_metric_mean", ""),
                "folds": item.get("n_primary_folds", ""),
                "selected": "yes" if item.get("selected") or item.get("model") == selected else "",
                "note": item.get("note", ""),
            }
        )
    return records


def _infer_task_type(schema: dict[str, Any]) -> str:
    if schema.get("time_column") and schema.get("entity_columns"):
        return "panel forecasting"
    if schema.get("target_column") and schema.get("row_id_column"):
        return "tabular regression"
    return "unknown/fallback"


def _feature_counts(feature_info: dict[str, Any] | None, schema: dict[str, Any]) -> dict[str, Any]:
    feature_info = feature_info or {}
    return {
        "final_feature_count": feature_info.get("final_feature_count") or feature_info.get("feature_count") or len(feature_info.get("feature_names") or []),
        "feature_columns_used": feature_info.get("feature_columns_used") or schema.get("feature_columns") or [],
        "numeric_columns": feature_info.get("numeric_columns") or schema.get("numeric_feature_columns") or [],
        "categorical_columns": feature_info.get("categorical_columns") or schema.get("categorical_feature_columns") or [],
        "text_columns": feature_info.get("text_columns") or schema.get("text_columns") or [],
        "path_columns": feature_info.get("path_columns") or schema.get("path_columns") or [],
        "preprocessing_notes": feature_info.get("preprocessing_notes") or [],
        "feature_set_name": feature_info.get("feature_set_name"),
        "available_feature_sets": feature_info.get("available_feature_sets") or [],
        "panel_history": feature_info.get("panel_history") or {},
        "recursive_panel_forecast": feature_info.get("recursive_panel_forecast") or {},
    }


def build_report_context(
    parsed_description: dict,
    data_inspection: dict,
    schema: dict,
    model_result: dict,
    submission_check: dict,
    runtime_info: dict | None = None,
    stress_test_info: dict | None = None,
) -> dict:
    """Build the canonical JSON-serializable report context."""
    runtime_info = runtime_info or {}
    feature_info = runtime_info.get("feature_info") or {}
    validation_info = runtime_info.get("validation") or {}
    submission_write = runtime_info.get("submission_write") or {}
    warnings = []
    warnings.extend(parsed_description.get("warnings") or [])
    warnings.extend(data_inspection.get("warnings") or [])
    warnings.extend(schema.get("warnings") or [])
    warnings.extend(runtime_info.get("warnings") or [])

    tables = data_inspection.get("tables") or {}
    files = data_inspection.get("files") or schema.get("files") or {}
    sample_meta = schema.get("sample_submission") or {}
    sample_shape = sample_meta.get("shape") or [None, None]
    prediction_rows = submission_check.get("row_count") or (sample_shape[0] if sample_shape else None)
    features = _feature_counts(feature_info, schema)
    diagnostic_records = _diagnostic_records(model_result)
    reports_dir = runtime_info.get("reports_dir")

    context = {
        "pipeline": {
            "name": "Award B Autonomous Analysis Pipeline",
            "stage": "Step 8 validation framework",
            "version": "0.1.0",
            "generated_at": _now_iso(),
            "python_executable": runtime_info.get("python_executable", sys.executable),
            "python_version": runtime_info.get("python_version", platform.python_version()),
            "random_state": runtime_info.get("random_state"),
            "command": runtime_info.get("command"),
            "output_dir": runtime_info.get("output_dir"),
            "runtime_seconds": runtime_info.get("runtime_seconds"),
        },
        "task": {
            "task_type": _infer_task_type(schema),
            "target_column": schema.get("target_column"),
            "row_id_column": schema.get("row_id_column"),
            "time_column": schema.get("time_column"),
            "time_resolution": schema.get("time_resolution") or {},
            "entity_columns": schema.get("entity_columns") or [],
            "category_columns": schema.get("category_columns") or [],
            "metric": (validation_info.get("metric_info") or {}).get("metric_name") or parsed_description.get("metric") or "MAE",
            "prediction_rows": prediction_rows,
        },
        "data": {
            "data_dir": schema.get("data_dir") or data_inspection.get("data_dir"),
            "files": list(files.keys()) if isinstance(files, dict) else files,
            "tables": tables,
            "table_summary": _table_records(tables),
            "missingness_summary": _missingness_summary(data_inspection),
            "target_table": schema.get("train_table"),
            "prediction_table": schema.get("validation_table"),
            "sample_submission": schema.get("sample_submission"),
        },
        "schema": {
            "train_file": schema.get("train_table_path"),
            "prediction_file": schema.get("validation_table_path"),
            "sample_submission_file": schema.get("sample_submission_path"),
            "target_column": schema.get("target_column"),
            "row_id_column": schema.get("row_id_column"),
            "time_column": schema.get("time_column"),
            "time_resolution": schema.get("time_resolution") or {},
            "entity_columns": schema.get("entity_columns") or [],
            "category_columns": schema.get("category_columns") or [],
            "join_key_candidates": schema.get("join_key_candidates") or [],
            "confidence": schema.get("confidence") or {},
            "description_files_mentioned": parsed_description.get("files_mentioned") or [],
            "description_excerpt": parsed_description.get("raw_text_excerpt", "")[:1000],
        },
        "validation": {
            "strategy": validation_info.get("strategy") or ("simple temporal holdout candidate" if schema.get("time_column") else "random holdout candidate"),
            "metric": validation_info.get("metric") or parsed_description.get("metric") or "MAE",
            "metric_info": validation_info.get("metric_info") or {},
            "implemented": validation_info.get("implemented", False),
            "n_folds": validation_info.get("n_folds", 0),
            "n_primary_folds": validation_info.get("n_primary_folds", 0),
            "n_diagnostic_folds": validation_info.get("n_diagnostic_folds", 0),
            "primary_fold_ids": validation_info.get("primary_fold_ids") or [],
            "diagnostic_fold_ids": validation_info.get("diagnostic_fold_ids") or [],
            "time_column": validation_info.get("time_column") or schema.get("time_column"),
            "time_resolution": validation_info.get("time_resolution") or schema.get("time_resolution") or {},
            "group_columns": validation_info.get("group_columns") or schema.get("entity_columns") or [],
            "category_columns": validation_info.get("category_columns") or schema.get("category_columns") or [],
            "notes": validation_info.get("notes")
            or "The current minimal stage prioritizes robust output generation. Model selection uses conservative fallback logic when validation scores are unavailable.",
            "holdout_periods": validation_info.get("holdout_periods") or [],
            "results_summary": validation_info.get("results_summary") or {},
            "warnings": validation_info.get("warnings") or [],
        },
        "features": features,
        "models": {
            "selected_model": model_result.get("selected_model"),
            "selected_feature_set": model_result.get("selected_feature_set"),
            "model_mode": model_result.get("model_mode"),
            "diagnostics": diagnostic_records,
            "diagnostic_summary": _model_diagnostic_summary(diagnostic_records),
            "diagnostics_path": str(Path(reports_dir) / "model_diagnostics.csv") if reports_dir else "reports/model_diagnostics.csv",
            "validation_results_path": str(Path(reports_dir) / "validation_results.csv") if reports_dir else "reports/validation_results.csv",
            "feature_count": model_result.get("feature_count") or features.get("final_feature_count"),
            "validation_summary": model_result.get("validation_results_summary") or validation_info.get("results_summary") or {},
            "selection_policy": "Use validation MAE when available; otherwise prefer a conservative fast-model ensemble or the strongest available baseline.",
        },
        "submission": {
            "path": runtime_info.get("submission_path"),
            "write_notes": submission_write,
            "check": submission_check,
            "status": "pass" if submission_check.get("ok") else "fail",
            "columns": submission_check.get("columns") or [],
            "row_count": submission_check.get("row_count"),
            "errors": submission_check.get("errors") or [],
        },
        "stress_test_info": stress_test_info or {},
        "warnings": warnings,
    }
    return to_jsonable(context)


def _md_table(records: list[dict[str, Any]], columns: list[str], max_rows: int = 20) -> list[str]:
    if not records:
        return ["No records available."]
    shown = records[:max_rows]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for record in shown:
        values = [str(record.get(col, "")).replace("|", "/").replace("\n", " ") for col in columns]
        values = [value[:120] + "..." if len(value) > 123 else value for value in values]
        lines.append("| " + " | ".join(values) + " |")
    if len(records) > max_rows:
        lines.append(f"\nShowing {max_rows} of {len(records)} records.")
    return lines


def _markdown_lines(context: dict[str, Any]) -> list[str]:
    pipeline = context.get("pipeline", {})
    task = context.get("task", {})
    data = context.get("data", {})
    schema = context.get("schema", {})
    validation = context.get("validation", {})
    features = context.get("features", {})
    models = context.get("models", {})
    submission = context.get("submission", {})
    warnings = context.get("warnings") or []
    submission_check = submission.get("check") or {}
    panel = features.get("panel_history") or {}
    recursive_panel = features.get("recursive_panel_forecast") or {}
    panel_audit = panel.get("safety_audit") or panel.get("fold_validation", {}).get("safety_audit") or {}
    validation_summary = validation.get("results_summary") or models.get("validation_summary") or {}
    metric_info = validation.get("metric_info") or {}
    model_diagnostics = models.get("diagnostics") or []
    tested_models = _tested_model_records(model_diagnostics)
    skipped_failed_models = _skipped_failed_model_records(model_diagnostics)
    model_diagnostics = models.get("diagnostics") or []
    tested_models = _tested_model_records(model_diagnostics)
    skipped_failed_models = _skipped_failed_model_records(model_diagnostics)

    lines: list[str] = [
        "# Award B Analysis Report",
        "",
        f"Generated: `{pipeline.get('generated_at')}`",
        f"Pipeline version: `{pipeline.get('version')}`",
        f"Output directory: `{pipeline.get('output_dir')}`",
        "",
        "## 1. Executive Summary",
        "",
        _executive_narrative(context),
        "",
        "At a glance:",
        "",
        f"- Task type: `{task.get('task_type')}` predicting target `{task.get('target_column')}` (row ID `{task.get('row_id_column')}`)",
        f"- Selected model: `{models.get('selected_model')}` on feature set `{models.get('selected_feature_set')}`",
        f"- Validation: `{validation.get('strategy')}` / `{str(validation.get('metric') or 'MAE').upper()}` = `{_fmt_num(validation_summary.get('selected_score'))}`",
        f"- Submission: `{task.get('prediction_rows')}` rows, status `{submission.get('status')}`, warnings `{len(warnings)}`",
        "",
        "## 2. Dataset Overview",
        "",
        f"- Data directory: `{data.get('data_dir')}`",
        f"- Files discovered: `{len(data.get('files') or [])}`",
        f"- Target table: `{schema.get('train_file')}`",
        f"- Prediction table: `{schema.get('prediction_file')}`",
        f"- Sample submission: `{schema.get('sample_submission_file')}`",
        "",
        "### Table Summary",
        "",
        *_md_table(data.get("table_summary") or [], ["file", "rows", "cols", "columns"]),
        "",
        "### Missingness Summary",
        "",
        *_md_table(data.get("missingness_summary") or [], ["file", "column", "missing_rate"], max_rows=10),
        "",
        f"- Numeric feature candidates: `{len(features.get('numeric_columns') or [])}`",
        f"- Categorical feature candidates: `{len(features.get('categorical_columns') or [])}`",
        f"- Text-like columns: `{len(features.get('text_columns') or [])}`",
        f"- Path/image-like columns: `{len(features.get('path_columns') or [])}`",
        "",
        "## 3. Task and Schema Inference",
        "",
        f"- Parsed files mentioned: `{_safe_join(schema.get('description_files_mentioned'))}`",
        f"- Inferred train file: `{schema.get('train_file')}`",
        f"- Inferred prediction file: `{schema.get('prediction_file')}`",
        f"- Inferred sample submission file: `{schema.get('sample_submission_file')}`",
        f"- Inferred target: `{schema.get('target_column')}`",
        f"- Inferred row ID: `{schema.get('row_id_column')}`",
        f"- Inferred time column: `{schema.get('time_column')}`",
        f"- Time order source: `{(schema.get('time_resolution') or {}).get('source')}`",
        f"- Time order file: `{(schema.get('time_resolution') or {}).get('mapping_file')}`",
        f"- Time order confidence: `{(schema.get('time_resolution') or {}).get('confidence')}`",
        f"- Inferred entity columns: `{_safe_join(schema.get('entity_columns'))}`",
        f"- Inferred category columns: `{_safe_join(schema.get('category_columns'))}`",
        f"- Join/alignment key candidates: `{_safe_join(schema.get('join_key_candidates'))}`",
        f"- Inference confidence: `{_fmt_confidence(schema.get('confidence'))}`",
        "",
        "## 4. Data Quality and Leakage Checks",
        "",
        f"- Duplicate row IDs in final submission: `{submission_check.get('duplicate_row_ids', 'checked by validator')}`",
        f"- Submission row count: `{submission_check.get('row_count')}`",
        f"- Submission columns: `{_safe_join(submission.get('columns'))}`",
        "- Hidden target labels were not used; prediction covariates are joined only through inferred keys.",
        "- Train/prediction feature alignment keeps only columns available on both sides, then adds safe derived features.",
        "- Missing values are handled with simple imputers.",
        "- Text columns are reduced to length and missingness features only.",
        "- Path/image-like columns are detected but image content is not loaded in this minimal stage.",
        "",
        "## 5. Validation Design",
        "",
        f"- Strategy: `{validation.get('strategy')}`",
        f"- Metric: `{validation.get('metric')}`",
        f"- Metric reason: `{metric_info.get('reason')}`",
        f"- Block metric column: `{metric_info.get('block_column')}`",
        f"- Implemented validation scores available: `{validation.get('implemented')}`",
        f"- Primary folds: `{validation.get('n_primary_folds')}`",
        f"- Diagnostic folds: `{validation.get('n_diagnostic_folds')}`",
        f"- Time column: `{validation.get('time_column')}`",
        f"- Time order source: `{(validation.get('time_resolution') or {}).get('source')}`",
        f"- Group columns: `{_safe_join(validation.get('group_columns'))}`",
        f"- Holdout periods: `{_safe_join(validation.get('holdout_periods'))}`",
        f"- Selected validation score: `{_fmt_num(validation_summary.get('selected_score'))}`",
        f"- Tie-breaker applied: `{validation_summary.get('tie_breaker_applied')}`",
        f"- Notes: {validation.get('notes')}",
        "- If a time-aware strategy exists, group and random folds are diagnostic only and do not override primary time folds.",
        "- Fold preprocessing is fit on fold-train rows only. Panel-history validation features use fold-train target history only.",
        "",
        "## 6. Feature Engineering",
        "",
        f"- Selected feature set: `{features.get('feature_set_name')}`",
        f"- Available feature sets: `{_safe_join(features.get('available_feature_sets'))}`",
        f"- Final feature count: `{features.get('final_feature_count')}`",
        f"- Numeric features ({len(features.get('numeric_columns') or [])}): `{_fmt_list(features.get('numeric_columns'), 12)}`",
        f"- Categorical features ({len(features.get('categorical_columns') or [])}): `{_fmt_list(features.get('categorical_columns'))}`",
        f"- Text-derived features ({len(features.get('text_columns') or [])}): `{_fmt_list(features.get('text_columns'))}`",
        f"- Path/image-like columns ignored as raw content: `{_fmt_list(features.get('path_columns'))}`",
        "- Numeric missingness and categorical unknowns are handled by sklearn preprocessing.",
        "- Time-derived ordinal/month/year/quarter/seasonal features are added when a time column is available.",
        "",
        "### Panel Target-History Features",
        "",
        f"- Enabled: `{panel.get('enabled', False)}`",
        f"- Time column: `{panel.get('time_column') or panel.get('capability', {}).get('time_column')}`",
        f"- Group columns: `{_safe_join(panel.get('group_columns') or panel.get('capability', {}).get('group_columns'))}`",
        f"- History feature count: `{panel.get('history_feature_count') or len(panel.get('history_feature_columns') or [])}`",
        f"- Safety status: `{panel_audit.get('status') or 'not_applicable'}`",
        "- Leakage policy: training rows use previous targets only; validation rows use fold-train target history only; prediction rows use training history only.",
        f"- Recursive forecast candidate enabled: `{recursive_panel.get('enabled', False)}`",
        "- Recursive forecast policy: future rows use prior actuals and prior period predictions as history when the recursive candidate is selected.",
    ]
    feature_notes = features.get("preprocessing_notes") or []
    lines.extend([f"- {note}" for note in feature_notes] or ["- No additional preprocessing notes."])
    lines.extend(
        [
            "",
            "## 7. Models Tested",
            "",
            *_model_summary_lines(models),
            "",
            "### Evaluated Candidates",
            "",
            *_md_table(_round_records(tested_models, ["selected_metric", "validation_mae"]), ["model", "feature_set", "tier", "status", "selected_metric", "folds", "selected", "note"], max_rows=80),
            "",
            "### Skipped / Failed Candidate Notes",
            "",
            f"- {len(skipped_failed_models)} skipped/failed candidate note(s) were recorded. Full details are available in `{models.get('diagnostics_path') or 'reports/model_diagnostics.csv'}`.",
            "",
            "## 8. Final Model Selection",
            "",
            f"- Selected model: `{models.get('selected_model')}`",
            f"- Selected feature set: `{models.get('selected_feature_set')}`",
            f"- Model mode: `{models.get('model_mode')}`",
            f"- Selected metric: `{validation_summary.get('selected_metric')}`",
            f"- Selected score: `{_fmt_num(validation_summary.get('selected_score'))}`",
            f"- Fallback score: `{_fmt_num(validation_summary.get('fallback_score'))}`",
            f"- Tie-breaker applied: `{validation_summary.get('tie_breaker_applied')}`",
            f"- Selection policy: {models.get('selection_policy')}",
            f"- Prediction write notes: `{_fmt_list((submission.get('write_notes') or {}).get('notes'))}`",
            "",
            "## 9. Submission Checks",
            "",
            f"- Output file path: `{submission.get('path')}`",
            f"- Exact columns: `{_safe_join(submission.get('columns'))}`",
            f"- Row count: `{submission.get('row_count')}`",
            f"- Pass/fail status: `{submission.get('status')}`",
            f"- Errors: `{_safe_join(submission.get('errors'))}`",
            "",
            "## 10. Limitations and Risks",
            "",
            "- Schema inference is heuristic and may be uncertain on unusual hidden data.",
            "- The model zoo is intentionally limited to small CPU-friendly baselines.",
            "- Panel history features are non-recursive; future-period short lags may be missing.",
            "- Optional Tier 2 models may be skipped under time or data-size constraints.",
            "- Validation may not match the hidden evaluation split exactly, especially when time windows shift.",
            "- Simple time folds are used when data is limited; full recursive forecast validation is not implemented yet.",
            "- Train/prediction distribution shift may reduce accuracy.",
            "- No external data, GPU-only models, neural networks, heavy image models, or semantic text models are used.",
            "- Hidden target values are unavailable and must not be inferred from leakage.",
        ]
    )
    lines.extend([f"- Warning: {warning}" for warning in warnings] or ["- No major warnings were recorded."])
    lines.extend(
        [
            "",
            "## 11. Reproducibility Notes",
            "",
            f"- Command: `{pipeline.get('command')}`",
            f"- Python executable: `{pipeline.get('python_executable')}`",
            f"- Python version: `{pipeline.get('python_version')}`",
            f"- Random seed: `{pipeline.get('random_state')}`",
            f"- Runtime seconds: `{_fmt_num(pipeline.get('runtime_seconds'))}`",
            f"- Markdown/report artifacts were generated automatically from `report_context.json`.",
        ]
    )
    return lines


def write_markdown_report(context: dict, output_path: str | Path) -> Path:
    """Write the structured markdown report."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(_markdown_lines(context)) + "\n", encoding="utf-8")
    return destination


def _paragraph_style_sheet():
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.enums import TA_CENTER

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontSize=18, leading=22, alignment=TA_CENTER, spaceAfter=18))
    styles.add(ParagraphStyle(name="ReportHeading", parent=styles["Heading2"], fontSize=12, leading=15, spaceBefore=12, spaceAfter=7))
    styles.add(ParagraphStyle(name="ReportBody", parent=styles["BodyText"], fontSize=9.5, leading=12, spaceAfter=5))
    styles.add(ParagraphStyle(name="ReportSmall", parent=styles["BodyText"], fontSize=7.5, leading=9))
    return styles


def _pdf_table(records: list[dict[str, Any]], columns: list[str], styles, max_rows: int = 20):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Table, TableStyle

    shown = records[:max_rows]
    data = [[Paragraph(str(col), styles["ReportSmall"]) for col in columns]]
    if shown:
        for record in shown:
            data.append(
                [
                    Paragraph(textwrap.shorten(str(record.get(col, "")), width=110, placeholder="..."), styles["ReportSmall"])
                    for col in columns
                ]
            )
    else:
        data.append([Paragraph("No records available.", styles["ReportSmall"])] + [Paragraph("", styles["ReportSmall"]) for _ in columns[1:]])
    table = Table(data, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _build_pdf_story(context: dict[str, Any]) -> list[Any]:
    from reportlab.platypus import PageBreak, Paragraph, Spacer

    styles = _paragraph_style_sheet()
    task = context.get("task", {})
    data = context.get("data", {})
    schema = context.get("schema", {})
    validation = context.get("validation", {})
    features = context.get("features", {})
    models = context.get("models", {})
    submission = context.get("submission", {})
    warnings = context.get("warnings") or []
    panel = features.get("panel_history") or {}
    recursive_panel = features.get("recursive_panel_forecast") or {}
    panel_audit = panel.get("safety_audit") or panel.get("fold_validation", {}).get("safety_audit") or {}
    validation_summary = validation.get("results_summary") or models.get("validation_summary") or {}
    metric_info = validation.get("metric_info") or {}
    model_diagnostics = models.get("diagnostics") or []
    tested_models = _tested_model_records(model_diagnostics)
    skipped_failed_models = _skipped_failed_model_records(model_diagnostics)

    story: list[Any] = [
        Paragraph("Award B Analysis Report", styles["ReportTitle"]),
        Paragraph(f"Generated: {context.get('pipeline', {}).get('generated_at')}", styles["ReportBody"]),
        Paragraph(f"Pipeline version: {context.get('pipeline', {}).get('version')}", styles["ReportBody"]),
        Paragraph(f"Output directory: {context.get('pipeline', {}).get('output_dir')}", styles["ReportBody"]),
        Spacer(1, 10),
    ]

    section_text = {
        "1. Executive Summary": [
            _executive_narrative(context),
            f"At a glance: {task.get('task_type')} task, target {task.get('target_column')}, row ID {task.get('row_id_column')}, {task.get('prediction_rows')} prediction rows.",
            f"Selected model: {models.get('selected_model')} on feature set {models.get('selected_feature_set')}; submission status: {submission.get('status')}; warnings recorded: {len(warnings)}.",
        ],
        "2. Dataset Overview": [
            f"Data directory: {data.get('data_dir')}. Files discovered: {len(data.get('files') or [])}.",
            f"Target table: {schema.get('train_file')}; prediction table: {schema.get('prediction_file')}; sample submission: {schema.get('sample_submission_file')}.",
            f"Feature candidates by type — numeric: {len(features.get('numeric_columns') or [])}, categorical: {len(features.get('categorical_columns') or [])}, text-like: {len(features.get('text_columns') or [])}, path/image-like: {len(features.get('path_columns') or [])}.",
        ],
        "3. Task and Schema Inference": [
            f"Target {schema.get('target_column')}, row ID {schema.get('row_id_column')}, time {schema.get('time_column')}, entities {_safe_join(schema.get('entity_columns'))}, categories {_safe_join(schema.get('category_columns'))}.",
            f"Join/alignment keys: {_safe_join(schema.get('join_key_candidates'))}. Inference confidence: {_fmt_confidence(schema.get('confidence'))}.",
        ],
        "4. Data Quality and Leakage Checks": [
            "The pipeline validates row count, row ID alignment, duplicate IDs, numeric predictions, and finite predictions.",
            "Hidden target labels are not used. Text columns are reduced to simple length/missingness features, and image/path content is not loaded.",
        ],
        "5. Validation Design": [
            f"Strategy: {validation.get('strategy')}. Metric: {validation.get('metric')}. Reason: {metric_info.get('reason')}.",
            f"Primary folds: {validation.get('n_primary_folds')}; diagnostic folds: {validation.get('n_diagnostic_folds')}; block column: {metric_info.get('block_column')}.",
            f"Time column: {validation.get('time_column')}; groups: {_safe_join(validation.get('group_columns'))}; holdout periods: {_fmt_list(validation.get('holdout_periods'))}.",
            f"Selected score: {_fmt_num(validation_summary.get('selected_score'))}; tie-breaker applied: {validation_summary.get('tie_breaker_applied')}.",
            str(validation.get("notes")),
            "When time-aware validation is available, group/random folds are diagnostic only. Fold preprocessing and panel history are fit from fold-train rows only.",
        ],
        "6. Feature Engineering": [
            f"Selected feature set: {features.get('feature_set_name')}. Available feature sets: {_safe_join(features.get('available_feature_sets'))}.",
            f"Final feature count: {features.get('final_feature_count')}. Numeric ({len(features.get('numeric_columns') or [])}): {_fmt_list(features.get('numeric_columns'), 12)}.",
            f"Categorical ({len(features.get('categorical_columns') or [])}): {_fmt_list(features.get('categorical_columns'))}. Text-derived: {_fmt_list(features.get('text_columns'))}. Path/image ignored as raw content: {_fmt_list(features.get('path_columns'))}.",
            f"Panel target-history enabled: {panel.get('enabled', False)}; groups: {_safe_join(panel.get('group_columns') or panel.get('capability', {}).get('group_columns'))}; safety: {panel_audit.get('status') or 'not_applicable'}.",
            f"Recursive panel forecast candidate enabled: {recursive_panel.get('enabled', False)}. If selected, future rows use prior actuals plus prior period predictions as history.",
        ],
        "7. Models Tested": [],
        "8. Final Model Selection": [
            f"Selected model: {models.get('selected_model')}; selected feature set: {models.get('selected_feature_set')}; model mode: {models.get('model_mode')}.",
            f"Selected metric: {validation_summary.get('selected_metric')}; selected score: {_fmt_num(validation_summary.get('selected_score'))}; fallback score: {_fmt_num(validation_summary.get('fallback_score'))}; tie-breaker applied: {validation_summary.get('tie_breaker_applied')}.",
            str(models.get("selection_policy")),
            f"Submission write notes: {_fmt_list((submission.get('write_notes') or {}).get('notes'))}.",
        ],
        "9. Submission Checks": [
            f"Output path: {submission.get('path')}. Columns: {_safe_join(submission.get('columns'))}. Row count: {submission.get('row_count')}. Status: {submission.get('status')}.",
            f"Errors: {_safe_join(submission.get('errors'))}.",
        ],
        "10. Limitations and Risks": [
            "Schema inference is heuristic. The model zoo is intentionally limited to small CPU-friendly baselines.",
            "Panel history features are non-recursive, so future-period short lags may be missing. Optional Tier 2 models may be skipped under time constraints.",
            "Validation may not match the hidden evaluation split exactly. Full recursive forecast validation is not implemented yet.",
            "Distribution shift may reduce accuracy. No external data, GPU-only models, neural networks, image models, or semantic text models are used.",
            "Warnings: " + (_safe_join(warnings) if warnings else "none"),
        ],
        "11. Reproducibility Notes": [
            f"Command: {context.get('pipeline', {}).get('command')}.",
            f"Python: {context.get('pipeline', {}).get('python_executable')} ({context.get('pipeline', {}).get('python_version')}).",
            f"Random seed: {context.get('pipeline', {}).get('random_state')}. Runtime seconds: {_fmt_num(context.get('pipeline', {}).get('runtime_seconds'))}.",
        ],
    }

    for title in REPORT_SECTIONS:
        story.append(Paragraph(title, styles["ReportHeading"]))
        if title == "2. Dataset Overview":
            for paragraph in section_text[title]:
                story.append(Paragraph(paragraph, styles["ReportBody"]))
            story.append(_pdf_table(data.get("table_summary") or [], ["file", "rows", "cols", "columns"], styles, max_rows=12))
            story.append(Spacer(1, 8))
            story.append(_pdf_table(data.get("missingness_summary") or [], ["file", "column", "missing_rate"], styles, max_rows=8))
        elif title == "7. Models Tested":
            for line in _model_summary_lines(models):
                story.append(Paragraph(line.removeprefix("- ").replace("`", ""), styles["ReportBody"]))
            max_model_rows = 80
            story.append(Paragraph("Evaluated candidates", styles["ReportBody"]))
            story.append(_pdf_table(_round_records(tested_models, ["selected_metric", "validation_mae"]), ["model", "feature_set", "tier", "status", "selected_metric", "folds", "selected", "note"], styles, max_rows=max_model_rows))
            if len(tested_models) > max_model_rows:
                story.append(Paragraph(f"Showing {max_model_rows} of {len(tested_models)} evaluated candidates. Full details are in the diagnostics CSV.", styles["ReportSmall"]))
            if skipped_failed_models:
                story.append(Spacer(1, 8))
                story.append(Paragraph("Skipped / failed candidate notes", styles["ReportBody"]))
                story.append(
                    Paragraph(
                        f"{len(skipped_failed_models)} skipped/failed candidate note(s) were recorded. Full details are available in {models.get('diagnostics_path') or 'reports/model_diagnostics.csv'}.",
                        styles["ReportSmall"],
                    )
                )
        else:
            for paragraph in section_text.get(title, []):
                story.append(Paragraph(str(paragraph), styles["ReportBody"]))
        story.append(Spacer(1, 8))
        if title == "6. Feature Engineering":
            story.append(PageBreak())
    return story


def _page_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, 24, f"Page {doc.page}")
    canvas.drawString(doc.leftMargin, 24, "Award B Analysis Report")
    canvas.restoreState()


def _write_minimal_pdf(pdf_path: Path, title: str, lines: list[str]) -> Path:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    page = canvas.Canvas(str(pdf_path), pagesize=letter)
    _, height = letter
    x = 54
    y = height - 54
    page.setFont("Helvetica-Bold", 14)
    page.drawString(x, y, title)
    y -= 24
    page.setFont("Helvetica", 10)
    for raw_line in lines:
        for line in textwrap.wrap(str(raw_line), width=95) or [""]:
            page.drawString(x, y, line)
            y -= 13
            if y < 54:
                page.showPage()
                page.setFont("Helvetica", 10)
                y = height - 54
    page.save()
    return pdf_path


def render_pdf_report(markdown_path: str | Path, pdf_path: str | Path, context: dict | None = None) -> Path:
    """Render the report PDF with ReportLab and a minimal fallback."""
    destination = Path(pdf_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate

        if context:
            story = _build_pdf_story(context)
        else:
            markdown = Path(markdown_path)
            text = markdown.read_text(encoding="utf-8", errors="replace") if markdown.exists() else "Award B report unavailable."
            styles = _paragraph_style_sheet()
            from reportlab.platypus import Paragraph, Spacer

            story = [Paragraph("Award B Analysis Report", styles["ReportTitle"])]
            for raw_line in text.splitlines():
                if raw_line.startswith("## "):
                    story.append(Paragraph(raw_line.replace("#", "").strip(), styles["ReportHeading"]))
                elif raw_line.startswith("# "):
                    continue
                elif raw_line.strip():
                    story.append(Paragraph(raw_line, styles["ReportBody"]))
                else:
                    story.append(Spacer(1, 4))

        doc = SimpleDocTemplate(str(destination), pagesize=letter, leftMargin=48, rightMargin=48, topMargin=48, bottomMargin=42)
        doc.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)
    except Exception as exc:
        _write_minimal_pdf(
            destination,
            "Award B Analysis Report",
            [
                "Fallback PDF renderer was used.",
                f"Rendering error: {exc}",
                "See report.md and report_context.json for full details.",
            ],
        )
    return destination


def write_report_bundle(context: dict, output_dir: str | Path) -> dict[str, Any]:
    """Write report.md, report.pdf, report_context.json, and report_assets/."""
    out_dir = ensure_dir(output_dir)
    assets_dir = ensure_dir(out_dir / "report_assets")
    context_path = out_dir / "report_context.json"
    markdown_path = out_dir / "report.md"
    pdf_path = out_dir / "report.pdf"
    warnings: list[str] = []
    status = "ok"

    try:
        write_json(context_path, context)
        write_markdown_report(context, markdown_path)
        render_pdf_report(markdown_path, pdf_path, context=context)
        if not pdf_path.exists() or pdf_path.stat().st_size < 1024:
            status = "fallback_pdf"
            warnings.append("PDF was created but is smaller than expected.")
            _write_minimal_pdf(
                pdf_path,
                "Award B Analysis Report",
                [
                    "Minimal fallback report.",
                    f"Target: {context.get('task', {}).get('target_column')}",
                    f"Row ID: {context.get('task', {}).get('row_id_column')}",
                    f"Selected model: {context.get('models', {}).get('selected_model')}",
                    f"Submission status: {context.get('submission', {}).get('status')}",
                    "Limitations: schema inference is heuristic and model search is intentionally minimal.",
                ],
            )
    except Exception as exc:
        status = "failed"
        warnings.append(str(exc))
        try:
            fallback_lines = [
                "# Award B Analysis Report",
                "",
                "## 1. Executive Summary",
                "",
                "Fallback report generation was used.",
                "",
                "## 3. Task and Schema Inference",
                "",
                f"Target: `{context.get('task', {}).get('target_column')}`",
                f"Row ID: `{context.get('task', {}).get('row_id_column')}`",
                "",
                "## 7. Models Tested",
                "",
                f"Selected model: `{context.get('models', {}).get('selected_model')}`",
                "",
                "## 9. Submission Checks",
                "",
                f"Submission status: `{context.get('submission', {}).get('status')}`",
                "",
                "## 10. Limitations and Risks",
                "",
                "Report generation failed before the rich report could be completed.",
            ]
            markdown_path.write_text("\n".join(fallback_lines) + "\n", encoding="utf-8")
            _write_minimal_pdf(pdf_path, "Award B Analysis Report", fallback_lines)
            write_json(context_path, context)
            status = "fallback_pdf"
        except Exception as fallback_exc:
            warnings.append(f"Fallback report generation also failed: {fallback_exc}")

    return {
        "markdown_path": str(markdown_path),
        "pdf_path": str(pdf_path),
        "context_path": str(context_path),
        "assets_dir": str(assets_dir),
        "status": status,
        "warnings": warnings,
    }


def write_report(sections: dict[str, str], output_path: str | Path) -> Path:
    """Backward-compatible markdown report helper."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# Award B Analysis Report", ""]
    for title, body in sections.items():
        lines.extend([f"## {title}", "", body.strip(), ""])
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination
