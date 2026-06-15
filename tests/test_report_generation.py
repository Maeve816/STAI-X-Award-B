"""Smoke tests for Award B report generation."""

from __future__ import annotations

from pathlib import Path

from src.reporting import REPORT_SECTIONS, write_report_bundle


def test_write_report_bundle_tiny_context(tmp_path: Path) -> None:
    context = {
        "pipeline": {"name": "test", "version": "0.1.0", "generated_at": "now", "output_dir": str(tmp_path)},
        "task": {"task_type": "tabular regression", "target_column": "y", "row_id_column": "row_id", "prediction_rows": 2},
        "data": {"files": [], "tables": {}, "table_summary": []},
        "schema": {"target_column": "y", "row_id_column": "row_id", "confidence": {}},
        "validation": {"strategy": "random holdout candidate", "metric": "MAE", "implemented": False, "notes": "test"},
        "features": {"final_feature_count": 1, "numeric_columns": ["x"], "categorical_columns": [], "text_columns": [], "path_columns": [], "preprocessing_notes": []},
        "models": {"selected_model": "global_mean", "diagnostics": [{"model": "global_mean", "status": "ok", "selected": "yes", "note": "test"}]},
        "submission": {"status": "pass", "columns": ["row_id", "y"], "row_count": 2, "check": {"ok": True}, "path": "submission.csv"},
        "warnings": [],
    }
    result = write_report_bundle(context, tmp_path)
    markdown = Path(result["markdown_path"])
    pdf = Path(result["pdf_path"])
    assert markdown.exists()
    assert pdf.exists()
    text = markdown.read_text(encoding="utf-8")
    for section in REPORT_SECTIONS:
        assert f"## {section}" in text


def test_models_tested_section_uses_evaluated_candidates(tmp_path: Path) -> None:
    context = {
        "pipeline": {"name": "test", "version": "0.1.0", "generated_at": "now", "output_dir": str(tmp_path)},
        "task": {"task_type": "tabular regression", "target_column": "y", "row_id_column": "row_id", "prediction_rows": 2},
        "data": {"files": [], "tables": {}, "table_summary": []},
        "schema": {"target_column": "y", "row_id_column": "row_id", "confidence": {}},
        "validation": {"strategy": "random", "metric": "MAE", "implemented": True, "notes": "test"},
        "features": {"final_feature_count": 1, "numeric_columns": ["x"], "categorical_columns": [], "text_columns": [], "path_columns": [], "preprocessing_notes": []},
        "models": {
            "selected_model": "ridge",
            "diagnostics": [
                {"model": "ridge", "feature_set": "basic", "tier": 1, "status": "ok", "selected_metric": 0.5, "folds": 2, "selected": "yes", "note": "trained"},
                {"model": "lasso", "feature_set": "basic", "tier": 1, "status": "skipped", "note": "unavailable"},
                {"model": "ridge", "feature_set": "basic", "status": "selected", "selected_metric": 0.5, "note": "selected_prediction=ridge__basic"},
            ],
        },
        "submission": {"status": "pass", "columns": ["row_id", "y"], "row_count": 2, "check": {"ok": True}, "path": "submission.csv"},
        "warnings": [],
    }

    result = write_report_bundle(context, tmp_path)
    text = Path(result["markdown_path"]).read_text(encoding="utf-8")

    assert "Evaluated candidates: `1`" in text
    assert "| ridge | basic | 1 | ok | 0.5 | 2 | yes | trained |" in text
    assert "1 skipped/failed candidate note(s) were recorded." in text
    assert "| lasso | basic | 1 | skipped | unavailable |" not in text
    assert "selected_prediction=ridge__basic" not in text
