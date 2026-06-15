"""Submission writing and validation for Award B."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


def _target_nonnegative(sample_submission: pd.DataFrame, target_col: str, predictions) -> bool:
    if target_col not in sample_submission.columns:
        return np.nanmin(np.asarray(predictions, dtype=float)) >= 0
    numeric = pd.to_numeric(sample_submission[target_col], errors="coerce")
    if numeric.notna().any():
        return bool((numeric.dropna() >= 0).all())
    return np.nanmin(np.asarray(predictions, dtype=float)) >= 0


def write_submission(sample_submission: pd.DataFrame, predictions, schema: dict, output_path: str | Path):
    """Write exactly row-id and target columns, preserving sample submission order."""
    row_id = schema.get("row_id_column") or sample_submission.columns[0]
    target = schema.get("target_column")
    if not target:
        raise ValueError("Cannot write submission without inferred target column.")
    if row_id not in sample_submission.columns:
        raise ValueError(f"Row ID column not found in sample submission: {row_id}")

    pred = np.asarray(predictions, dtype=float).reshape(-1)
    if len(pred) != len(sample_submission):
        raise ValueError(f"Prediction length {len(pred)} does not match sample submission rows {len(sample_submission)}.")
    if not np.isfinite(pred).all():
        finite = pred[np.isfinite(pred)]
        fill_value = float(np.mean(finite)) if len(finite) else 0.0
        pred = np.where(np.isfinite(pred), pred, fill_value)

    notes: list[str] = []
    if _target_nonnegative(sample_submission, target, pred):
        pred = np.clip(pred, 0, None)
        notes.append("Predictions clipped to nonnegative values.")

    out = pd.DataFrame({row_id: sample_submission[row_id].to_numpy(), target: pred})
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(destination, index=False)
    return {"path": str(destination), "notes": notes, "columns": out.columns.tolist(), "row_count": len(out)}


def validate_submission(submission_path: str | Path, sample_submission_path: str | Path, schema: dict):
    """Validate submission schema and finite numeric predictions."""
    submission = Path(submission_path)
    sample_path = Path(sample_submission_path)
    errors: list[str] = []
    if not submission.exists():
        return {"ok": False, "errors": [f"Submission file does not exist: {submission}"]}
    if not sample_path.exists():
        return {"ok": False, "errors": [f"Sample submission file does not exist: {sample_path}"]}

    sub = pd.read_csv(submission)
    sample = pd.read_csv(sample_path)
    row_id = schema.get("row_id_column") or sample.columns[0]
    target = schema.get("target_column")
    expected_columns = [row_id, target]
    if list(sub.columns) != expected_columns:
        errors.append(f"Submission columns must be exactly {expected_columns}; got {list(sub.columns)}.")
    if len(sub) != len(sample):
        errors.append(f"Submission row count {len(sub)} does not match sample row count {len(sample)}.")
    if row_id not in sub.columns or row_id not in sample.columns:
        errors.append(f"Row ID column missing: {row_id}")
    elif not sub[row_id].equals(sample[row_id]):
        errors.append("Submission row IDs do not match sample submission order.")
    if row_id in sub.columns and sub[row_id].duplicated().any():
        errors.append("Submission contains duplicated row IDs.")
    if target in sub.columns:
        pred = pd.to_numeric(sub[target], errors="coerce")
        if pred.isna().any():
            errors.append("Submission target column contains non-numeric or NaN values.")
        if not pred.map(lambda x: math.isfinite(float(x)) if pd.notna(x) else False).all():
            errors.append("Submission target column contains non-finite values.")
    else:
        errors.append(f"Target column missing: {target}")
    return {"ok": not errors, "errors": errors, "row_count": int(len(sub)), "columns": sub.columns.tolist()}


def validate_submission_file(submission_path: str | Path, sample_submission_path: str | Path) -> list[str]:
    """Backward-compatible validation helper."""
    sample = pd.read_csv(sample_submission_path)
    schema = {"row_id_column": sample.columns[0], "target_column": sample.columns[1] if len(sample.columns) > 1 else None}
    return validate_submission(submission_path, sample_submission_path, schema)["errors"]
