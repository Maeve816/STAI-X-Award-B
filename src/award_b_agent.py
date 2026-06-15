"""Top-level orchestration for the stage 1-3 Award B pipeline."""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .data_inspector import inspect_data_dir
from .features import build_features
from .metrics import infer_metric_from_schema
from .models import train_model_zoo
from .reporting import build_report_context, write_report_bundle
from .reviewer_checklist import run_simulated_reviewer
from .schema_inference import infer_schema
from .submission import validate_submission, write_submission
from .task_parser import parse_data_description
from .utils import ensure_dir, write_json
from .validation import build_validation_plan, infer_prediction_horizon_periods


def _load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() in {".json", ".jsonl"}:
        return pd.read_json(path, lines=path.suffix.lower() == ".jsonl")
    raise ValueError(f"Unsupported table type: {path}")


def _resolve_data_path(data_dir: Path, relative_path: str | None) -> Path | None:
    if not relative_path:
        return None
    path = data_dir / relative_path
    return path if path.exists() else None


def _resolve_mentioned_path(data_dir: Path, mentioned: str | None) -> Path | None:
    if not mentioned:
        return None
    normalized = mentioned.replace("\\", "/").strip("./")
    direct = data_dir / normalized
    if direct.exists():
        return direct
    for path in data_dir.rglob("*"):
        if path.is_file() and (path.relative_to(data_dir).as_posix().endswith(normalized) or normalized.endswith(path.relative_to(data_dir).as_posix())):
            return path
    return None


def _merge_on_common_keys(left: pd.DataFrame, right: pd.DataFrame, target: str | None) -> pd.DataFrame:
    common = [col for col in left.columns if col in right.columns and col != target]
    if not common:
        return left.copy()
    right_extra = [col for col in right.columns if col not in left.columns]
    if not right_extra:
        return left.copy()
    deduped_right = right[common + right_extra].drop_duplicates(subset=common)
    return left.merge(deduped_right, on=common, how="left")


def _prepare_train_and_prediction_tables(data_dir: Path, schema: dict, parsed: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Path]:
    sample_path = _resolve_data_path(data_dir, schema.get("sample_submission_path"))
    train_path = _resolve_data_path(data_dir, schema.get("train_table_path"))
    pred_path = _resolve_data_path(data_dir, schema.get("validation_table_path"))
    if sample_path is None:
        raise ValueError("Sample submission table could not be resolved.")
    if train_path is None:
        raise ValueError("Training target table could not be resolved.")
    sample = _load_table(sample_path)
    train = _load_table(train_path)
    pred = sample.copy()
    if pred_path is not None:
        pred_cov = _load_table(pred_path)
        pred = _merge_on_common_keys(pred, pred_cov, schema.get("target_column"))

    covariates_path = _resolve_mentioned_path(data_dir, parsed.get("covariates_file"))
    if covariates_path is not None and covariates_path != train_path:
        train_cov = _load_table(covariates_path)
        train = _merge_on_common_keys(train, train_cov, schema.get("target_column"))

    return train, pred, sample, sample_path


def run_award_b_analysis(
    data_dir,
    output_dir,
    description_path=None,
    quick: bool = False,
    random_state: int = 42,
    invoke_chatgpt_subagent_test: bool = False,
    model_mode: str = "full",
    enable_panel_history: bool = True,
    time_budget_min: float | None = None,
    validation_strategy: str = "auto",
    max_validation_folds: int = 5,
    holdout_fraction: float = 0.2,
    disable_diagnostic_folds: bool = False,
    metric: str = "auto",
    tuning_mode: str = "on",
    tuning_top_k_candidates: int = 5,
    tuning_n_trials: int = 8,
    tuning_timeout_seconds: int = 60,
) -> dict[str, Any]:
    """Run the Award B parser, inference, feature, model, submission, and report pipeline."""
    start_time = time.perf_counter()
    data_path = Path(data_dir).resolve()
    out_path = ensure_dir(output_dir)
    reports_dir = ensure_dir(out_path / "reports") if out_path.name != "reports" and out_path == Path.cwd().resolve() else out_path

    description = Path(description_path).resolve() if description_path else data_path / "DATA_DESCRIPTION.md"
    parsed = parse_data_description(description)
    inspection = inspect_data_dir(data_path, max_rows=500 if quick else 2000)
    schema = infer_schema(data_path, parsed)
    train_df, pred_df, sample_submission, sample_path = _prepare_train_and_prediction_tables(data_path, schema, parsed)

    effective_max_validation_folds = max_validation_folds
    effective_disable_diagnostic_folds = disable_diagnostic_folds
    time_budget_validation_note = None
    validation_horizon_periods = infer_prediction_horizon_periods(pred_df, schema)
    if time_budget_min is not None and time_budget_min < 20:
        effective_max_validation_folds = min(max_validation_folds, 2)
        effective_disable_diagnostic_folds = True
        time_budget_validation_note = "Reduced validation folds and disabled diagnostic folds because the requested time budget is low."

    validation_plan = build_validation_plan(
        train_df,
        schema,
        strategy=validation_strategy,
        random_state=random_state,
        max_folds=effective_max_validation_folds,
        holdout_fraction=holdout_fraction,
        validation_horizon_periods=validation_horizon_periods,
        include_diagnostic_folds=not effective_disable_diagnostic_folds,
    )
    if validation_horizon_periods:
        validation_plan.setdefault("warnings", []).append(
            f"Aligned time validation horizon to prediction horizon: {validation_horizon_periods} periods."
        )
    if time_budget_validation_note:
        validation_plan.setdefault("warnings", []).append(time_budget_validation_note)
    metric_info = infer_metric_from_schema(schema, parsed)
    if metric != "auto":
        metric_info["metric_name"] = metric
        metric_info["reason"] = f"Metric forced by CLI: {metric}"
    feature_result = build_features(
        train_df,
        pred_df,
        schema,
        enable_panel_history=enable_panel_history,
        fold_info=validation_plan,
    )
    feature_sets = feature_result.get("available_feature_sets") or [feature_result]
    selected_feature_set = feature_result.get("feature_set_name", "basic")
    panel_history_diagnostics = feature_result.get("diagnostics", {}).get("panel_history", {})
    feature_info = {
        "final_feature_count": len(feature_result.get("feature_names") or []),
        "feature_set_name": selected_feature_set,
        "available_feature_sets": [item.get("feature_set_name") for item in feature_sets],
        "feature_names": feature_result.get("feature_names") or [],
        "feature_columns_used": feature_result.get("feature_columns_used") or [],
        "numeric_columns": feature_result.get("numeric_columns") or [],
        "categorical_columns": feature_result.get("categorical_columns") or [],
        "text_columns": feature_result.get("text_columns") or [],
        "path_columns": feature_result.get("path_columns") or [],
        "preprocessing_notes": feature_result.get("preprocessing_notes") or [],
        "panel_history": panel_history_diagnostics,
    }
    model_result = train_model_zoo(
        feature_sets,
        validation_plan=validation_plan,
        schema=schema,
        mode=model_mode,
        time_budget_seconds=int(time_budget_min * 60) if time_budget_min else None,
        random_state=random_state,
        metric_info=metric_info,
        tuning_mode=tuning_mode,
        tuning_top_k_candidates=tuning_top_k_candidates,
        tuning_n_trials=tuning_n_trials,
        tuning_timeout_seconds=tuning_timeout_seconds,
    )
    model_selected_feature = model_result.get("selected_feature_set") or selected_feature_set
    selected_feature_details = next((item for item in feature_sets if item.get("feature_set_name") == model_selected_feature), feature_result)
    feature_info.update(
        {
            "final_feature_count": len(selected_feature_details.get("feature_names") or []),
            "feature_set_name": model_selected_feature,
            "feature_names": selected_feature_details.get("feature_names") or feature_info["feature_names"],
            "feature_columns_used": selected_feature_details.get("feature_columns_used") or feature_info["feature_columns_used"],
            "numeric_columns": selected_feature_details.get("numeric_columns") or feature_info["numeric_columns"],
            "categorical_columns": selected_feature_details.get("categorical_columns") or feature_info["categorical_columns"],
            "text_columns": selected_feature_details.get("text_columns") or feature_info["text_columns"],
            "path_columns": selected_feature_details.get("path_columns") or feature_info["path_columns"],
            "preprocessing_notes": selected_feature_details.get("preprocessing_notes") or feature_info["preprocessing_notes"],
        }
    )

    submission_path = out_path / "submission.csv"
    write_info = write_submission(sample_submission, model_result["selected_prediction"], schema, submission_path)
    validation_result = validate_submission(submission_path, sample_path, schema)

    diagnostics = pd.DataFrame(model_result["diagnostics"])
    diagnostics_path = reports_dir / "model_diagnostics.csv"
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(diagnostics_path, index=False)
    pd.DataFrame(model_result.get("validation_results") or []).to_csv(reports_dir / "validation_results.csv", index=False)

    runtime_info = {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "random_state": random_state,
        "command": " ".join([Path(sys.executable).name, "run_award_b.py", "--data-dir", str(data_path), "--output-dir", str(out_path)]),
        "output_dir": str(out_path),
        "reports_dir": str(reports_dir),
        "submission_path": str(submission_path),
        "runtime_seconds": round(time.perf_counter() - start_time, 3),
        "feature_info": feature_info,
        "submission_write": write_info,
        "validation": {
            "strategy": validation_plan.get("strategy"),
            "metric": metric_info.get("metric_name") or parsed.get("metric") or "MAE",
            "metric_info": metric_info,
            "plan": validation_plan,
            "implemented": bool(validation_plan.get("primary_fold_ids")),
            "n_folds": len(validation_plan.get("folds") or []),
            "n_primary_folds": len(validation_plan.get("primary_fold_ids") or []),
            "n_diagnostic_folds": len(validation_plan.get("diagnostic_fold_ids") or []),
            "primary_fold_ids": validation_plan.get("primary_fold_ids") or [],
            "diagnostic_fold_ids": validation_plan.get("diagnostic_fold_ids") or [],
            "time_column": validation_plan.get("time_column"),
            "group_columns": validation_plan.get("group_columns") or [],
            "category_columns": validation_plan.get("category_columns") or [],
            "holdout_periods": validation_plan.get("holdout_periods") or [],
            "notes": "Validation uses auto-selected time, group, or random folds. Panel-history validation uses fold-train target history only.",
            "warnings": validation_plan.get("warnings") or [],
            "results_summary": model_result.get("validation_results_summary") or {},
        },
        "model_mode": model_mode,
        "tuning": model_result.get("tuning") or {},
        "enable_panel_history": enable_panel_history,
    }
    report_model_result = {key: value for key, value in model_result.items() if key != "predictions"}
    context = build_report_context(
        parsed_description=parsed,
        data_inspection=inspection,
        schema=schema,
        model_result=report_model_result,
        submission_check=validation_result,
        runtime_info=runtime_info,
    )

    feature_diagnostics = {
        "selected_feature_set": model_result.get("selected_feature_set") or selected_feature_set,
        "available_feature_sets": [
            {
                "name": item.get("feature_set_name"),
                "feature_count": len(item.get("feature_names") or []),
                "has_validation": bool(item.get("validation")),
                "diagnostics": item.get("diagnostics", {}),
            }
            for item in feature_sets
        ],
        "panel_history": panel_history_diagnostics,
    }

    write_json(reports_dir / "schema_inference.json", schema)
    write_json(reports_dir / "data_inspection.json", inspection)
    write_json(reports_dir / "validation_plan.json", validation_plan)
    write_json(reports_dir / "validation_results_summary.json", model_result.get("validation_results_summary") or {})
    write_json(reports_dir / "validation_metric_diagnostics.json", model_result.get("validation_metric_diagnostics") or {})
    write_json(reports_dir / "feature_diagnostics.json", feature_diagnostics)
    if panel_history_diagnostics:
        write_json(reports_dir / "panel_history_diagnostics.json", panel_history_diagnostics)
    write_json(
        reports_dir / "model_selection.json",
        {
            "selected_model": model_result.get("selected_model"),
            "selected_prediction_key": model_result.get("selected_prediction_key"),
            "selected_feature_set": model_result.get("selected_feature_set"),
            "model_mode": model_mode,
            "tuning": model_result.get("tuning") or {},
            "validation_strategy": validation_plan.get("strategy"),
            "selected_metric": metric_info.get("metric_name"),
            "selected_score": (model_result.get("validation_results_summary") or {}).get("selected_score"),
            "tie_breaker_applied": (model_result.get("validation_results_summary") or {}).get("tie_breaker_applied"),
        },
    )
    report_bundle = write_report_bundle(context, out_path)
    report_md = Path(report_bundle["markdown_path"])
    report_pdf = Path(report_bundle["pdf_path"])
    if reports_dir != out_path:
        # Official-style mode writes submission/report to root and diagnostics to root/reports.
        # Keep the structured report context alongside diagnostics too.
        write_json(reports_dir / "report_context.json", context)

    reviewer_result = None
    if invoke_chatgpt_subagent_test:
        try:
            reviewer_result = run_simulated_reviewer(out_path, schema=schema)
        except Exception as exc:
            reviewer_result = {"status": "failed", "findings": [str(exc)], "path": None}

    summary = {
        "data_dir": str(data_path),
        "output_dir": str(out_path),
        "reports_dir": str(reports_dir),
        "description_path": str(description),
        "schema": {
            "row_id_column": schema.get("row_id_column"),
            "target_column": schema.get("target_column"),
            "time_column": schema.get("time_column"),
            "entity_columns": schema.get("entity_columns"),
            "category_columns": schema.get("category_columns"),
        },
        "selected_model": model_result["selected_model"],
        "selected_feature_set": model_result.get("selected_feature_set"),
        "feature_sets_tried": [item.get("feature_set_name") for item in feature_sets],
        "panel_history_enabled": bool(panel_history_diagnostics.get("enabled")),
        "panel_history_safety_status": (panel_history_diagnostics.get("safety_audit") or {}).get("status")
        or (panel_history_diagnostics.get("fold_validation", {}).get("status") if isinstance(panel_history_diagnostics.get("fold_validation"), dict) else None),
        "validation_strategy": validation_plan.get("strategy"),
        "validation_folds": len(validation_plan.get("folds") or []),
        "primary_validation_folds": len(validation_plan.get("primary_fold_ids") or []),
        "diagnostic_validation_folds": len(validation_plan.get("diagnostic_fold_ids") or []),
        "selected_metric": metric_info.get("metric_name"),
        "selected_score": (model_result.get("validation_results_summary") or {}).get("selected_score"),
        "tie_breaker_applied": (model_result.get("validation_results_summary") or {}).get("tie_breaker_applied"),
        "model_mode": model_mode,
        "tuning": model_result.get("tuning") or {},
        "submission_path": str(submission_path),
        "report_pdf_path": str(report_pdf),
        "report_md_path": str(report_md),
        "submission_validation": validation_result,
        "report_bundle": report_bundle,
        "reviewer_result": reviewer_result,
        "warnings": parsed.get("warnings", []) + inspection.get("warnings", []) + schema.get("warnings", []) + report_bundle.get("warnings", []),
    }
    write_json(reports_dir / "analysis_summary.json", summary)
    return summary


def do_data_analysis(data_dir: str | Path = "data", output_dir: str | Path = ".") -> dict[str, Any]:
    """Compatibility entry point for the official Award B prompt."""
    return run_award_b_analysis(data_dir=data_dir, output_dir=output_dir)
