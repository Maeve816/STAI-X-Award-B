"""Heuristic parser for Award B DATA_DESCRIPTION.md files."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


FILE_PATTERN = re.compile(r"[\w./\\-]+\.(?:csv|parquet|json)", re.IGNORECASE)
INLINE_CODE_PATTERN = re.compile(r"`([^`]+)`")
LIST_COLUMNS_PATTERN = re.compile(r"(?:columns?|schema)\s*(?:(?:are|is)\s*:?\s*|[:=]\s*)([A-Za-z0-9_, `./\\-]+)", re.IGNORECASE)
TARGET_COLUMN_HINTS = {"target", "label", "y", "rate", "value", "outcome", "score", "response"}
INVALID_COLUMN_NAMES = {"hidden", "held", "unavailable", "unknown", "masked", "redacted", "suppressed"}


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip().strip("`'\".,:;()[]")
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            result.append(cleaned)
    return result


def _find_near_file(files: list[str], keywords: list[str]) -> str | None:
    for keyword in keywords:
        for file_name in files:
            normalized = file_name.lower().replace("\\", "/")
            if keyword in normalized:
                return file_name
    return None


def _extract_column_after_label(text: str, labels: list[str]) -> str | None:
    quoted = "|".join(re.escape(label) for label in labels)
    patterns = [
        rf"(?:{quoted})\s*(?:column|name)?\s*(?:is|=|:)\s*`?([A-Za-z_][A-Za-z0-9_]*)`?",
        rf"`?([A-Za-z_][A-Za-z0-9_]*)`?\s*(?:is|as)\s*(?:the\s*)?(?:{quoted})(?:\s*column)?",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def _valid_column_name(column: str | None) -> str | None:
    if not column:
        return None
    if column.lower() in INVALID_COLUMN_NAMES:
        return None
    return column


def _infer_target_from_submission_columns(columns: list[str], row_id_column: str | None) -> str | None:
    non_id = [column for column in columns if column != row_id_column]
    hinted = [
        column
        for column in non_id
        if column.lower() in TARGET_COLUMN_HINTS or any(hint in column.lower() for hint in TARGET_COLUMN_HINTS)
    ]
    if hinted:
        return hinted[-1]
    if len(non_id) == 1:
        return non_id[0]
    return None


def _extract_submission_columns(text: str) -> list[str]:
    candidates: list[str] = []
    for line in text.splitlines():
        lower = line.lower()
        if "submission" not in lower and "columns" not in lower:
            continue
        if ":" in line and "column" in lower:
            candidates.extend(re.split(r"[,|]", line.split(":", 1)[1]))
            continue
        code_cols = [
            token
            for token in INLINE_CODE_PATTERN.findall(line)
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", token)
        ]
        if len(code_cols) >= 2:
            candidates.extend(code_cols)
            continue
        match = LIST_COLUMNS_PATTERN.search(line)
        if match:
            raw = match.group(1)
            candidates.extend(re.split(r"[,|]", raw))

    if not candidates:
        for match in re.finditer(r"row_id\s*,\s*([A-Za-z_][A-Za-z0-9_]*)", text, re.IGNORECASE):
            candidates.extend(["row_id", match.group(1)])
    return _dedupe(candidates)


def _extract_hinted_columns(text: str, tokens: list[str]) -> list[str]:
    hints: list[str] = []
    inline = INLINE_CODE_PATTERN.findall(text)
    for column in inline:
        normalized = column.lower()
        if any(token in normalized for token in tokens) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", column):
            hints.append(column)
    for line in text.splitlines():
        lower = line.lower()
        if any(token in lower for token in tokens):
            hints.extend(
                token
                for token in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", line)
                if any(hint in token.lower() for hint in tokens)
            )
    return _dedupe(hints)


def _extract_labeled_column_hint(text: str, labels: list[str]) -> list[str]:
    column = _extract_column_after_label(text, labels)
    if column and column.lower() not in {label.lower() for label in labels}:
        return [column]
    return []


def parse_data_description(path: str | Path) -> dict[str, Any]:
    """Parse a free-form markdown data description into structured hints."""
    description_path = Path(path)
    warnings: list[str] = []
    if not description_path.exists():
        return {
            "description_path": str(description_path),
            "raw_text_excerpt": "",
            "files_mentioned": [],
            "train_file": None,
            "covariates_file": None,
            "validation_file": None,
            "sample_submission_file": None,
            "target_column": None,
            "row_id_column": None,
            "submission_columns": [],
            "metric": None,
            "time_column_hints": [],
            "entity_column_hints": [],
            "category_column_hints": [],
            "warnings": [f"Description file not found: {description_path}"],
        }

    text = description_path.read_text(encoding="utf-8", errors="replace")
    files = _dedupe(FILE_PATTERN.findall(text))
    lower = text.lower()

    target_column = _valid_column_name(_extract_column_after_label(text, ["target", "prediction target", "label", "response"]))
    row_id_column = _valid_column_name(_extract_column_after_label(text, ["row id", "row_id", "identifier", "id"]))
    submission_columns = _extract_submission_columns(text)
    if not row_id_column:
        for column in submission_columns:
            if column.lower() in {"row_id", "id", "sample_id"}:
                row_id_column = column
                break
    if not target_column and len(submission_columns) >= 2:
        target_column = _infer_target_from_submission_columns(submission_columns, row_id_column)

    metric = None
    for name in ["MAE", "RMSE", "MSE", "MAPE", "AUC", "accuracy", "logloss", "log loss"]:
        if re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE):
            metric = name.upper().replace(" ", "_")
            break

    if "hidden target" in lower or "hidden labels" in lower or "held-out target" in lower:
        warnings.append("Description mentions hidden target labels; do not use unavailable labels.")

    time_labeled = _extract_labeled_column_hint(text, ["time", "time column", "period", "date", "month", "year"])
    entity_labeled = _extract_labeled_column_hint(text, ["entity", "entity column", "unit", "site", "region", "location"])
    category_labeled = _extract_labeled_column_hint(text, ["category", "category column", "type", "class", "group"])
    time_hints = _dedupe(time_labeled + _extract_hinted_columns(text, ["period", "time", "date", "month", "year", "timestamp", "cycle", "window"]))
    entity_hints = _dedupe(entity_labeled + _extract_hinted_columns(text, ["entity", "site", "unit", "jurisdiction", "state", "region", "location", "facility", "area", "branch", "service"]))
    category_hints = _dedupe(category_labeled + _extract_hinted_columns(text, ["category", "type", "class", "block", "group", "kind", "activity", "condition", "event"]))
    explicit_non_category = set(time_labeled + entity_labeled + [item for item in [target_column, row_id_column] if item])
    category_hints = [col for col in category_hints if col not in explicit_non_category]

    result = {
        "description_path": str(description_path),
        "raw_text_excerpt": text[:2000],
        "files_mentioned": files,
        "train_file": _find_near_file(files, ["train", "training"]),
        "covariates_file": _find_near_file(files, ["covariate", "feature"]),
        "validation_file": _find_near_file(files, ["validation", "valid", "val", "test", "predict"]),
        "sample_submission_file": _find_near_file(files, ["sample_submission", "submission"]),
        "target_column": target_column,
        "row_id_column": row_id_column,
        "submission_columns": submission_columns,
        "metric": metric,
        "time_column_hints": time_hints,
        "entity_column_hints": entity_hints,
        "category_column_hints": category_hints,
        "warnings": warnings,
    }
    return result
