"""Metric helpers for Award B validation and reporting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def mae(y_true, y_pred) -> float:
    """Compute mean absolute error using finite pairs only."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(y_true_arr[mask] - y_pred_arr[mask])))


def mean_absolute_error_safe(y_true, y_pred) -> float | None:
    """Backward-compatible MAE helper returning None when unavailable."""
    value = mae(y_true, y_pred)
    return None if not np.isfinite(value) else value


def block_mae(y_true, y_pred, block_values=None) -> float:
    """Compute equal-weighted block MAE, or regular MAE if no blocks exist."""
    diagnostics = block_mae_diagnostics(y_true, y_pred, block_values)
    value = diagnostics.get("block_mae")
    return float(value) if value is not None and np.isfinite(value) else float("nan")


def block_mae_diagnostics(y_true, y_pred, block_values=None) -> dict[str, Any]:
    """Return block MAE and per-block diagnostics."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    finite = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    regular = mae(y_true_arr, y_pred_arr)
    if block_values is None:
        return {
            "mae": None if not np.isfinite(regular) else regular,
            "block_mae": None if not np.isfinite(regular) else regular,
            "n_blocks": 0,
            "per_block": [],
        }

    blocks = pd.Series(block_values).astype(str).to_numpy()
    per_block: list[dict[str, Any]] = []
    for block in sorted(pd.unique(blocks)):
        mask = finite & (blocks == block)
        if not mask.any():
            continue
        value = float(np.mean(np.abs(y_true_arr[mask] - y_pred_arr[mask])))
        per_block.append({"block": str(block), "mae": value, "n_rows": int(mask.sum())})
    if not per_block:
        block_value = regular
    else:
        block_value = float(np.mean([item["mae"] for item in per_block]))
    return {
        "mae": None if not np.isfinite(regular) else regular,
        "block_mae": None if not np.isfinite(block_value) else block_value,
        "n_blocks": len(per_block),
        "per_block": per_block,
    }


def infer_metric_from_schema(schema: dict, parsed_description: dict | None = None) -> dict:
    """Infer primary validation metric from description and schema."""
    parsed_description = parsed_description or {}
    text = " ".join(
        str(parsed_description.get(key, ""))
        for key in ["raw_text_excerpt", "metric", "description_path"]
    ).lower()
    warnings: list[str] = []
    category_columns = schema.get("category_columns") or []
    block_column = category_columns[0] if category_columns else None
    block_mentions = [
        "block-averaged",
        "block averaged",
        "block average",
        "equal category",
        "category contribution",
        "averaged over categories",
        "average over categories",
    ]
    if any(phrase in text for phrase in block_mentions):
        if not block_column:
            warnings.append("Description suggests a block metric but no category/block column was inferred.")
        return {
            "metric_name": "block_mae",
            "block_column": block_column,
            "reason": "Description mentions block/equal-category MAE.",
            "warnings": warnings,
            "report_regular_mae": True,
        }
    if block_column and schema.get("time_column"):
        return {
            "metric_name": "mae",
            "block_column": block_column,
            "reason": "Category blocks exist; report block_mae diagnostically while using MAE as primary.",
            "warnings": warnings,
            "report_regular_mae": True,
            "report_block_mae": True,
        }
    return {
        "metric_name": "mae",
        "block_column": None,
        "reason": "No block-averaged metric was inferred.",
        "warnings": warnings,
        "report_regular_mae": True,
    }
