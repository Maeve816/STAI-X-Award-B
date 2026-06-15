"""Synthetic hidden-dataset stress cases for Award B development."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticCase:
    """Configuration for one synthetic stress dataset."""

    case_id: str
    description: str
    row_id_col: str
    target_col: str
    time_col: str | None
    entity_col: str | None
    category_col: str | None
    train_periods: int = 24
    pred_periods: int = 5
    entity_count: int = 10
    categories: tuple[str, ...] = ("low", "medium", "high")
    period_style: str = "P"
    layout: str = "standard"
    description_style: str = "complete"
    include_text_train: bool = True
    include_text_pred: bool = True
    missing_covariates: bool = False
    signed_target: bool = False
    no_time_tabular: bool = False
    root_files: bool = False
    extra_prediction_entity: bool = False
    panel_lag_signal: bool = False
    block_metric_description: bool = False
    constant_target: bool = False
    file_names: dict[str, str] = field(default_factory=dict)


def get_synthetic_cases() -> list[SyntheticCase]:
    """Return required synthetic stress test case definitions."""
    return [
        SyntheticCase(
            case_id="case_00_baseline_task_like_synthetic",
            description="Task-like synthetic panel with familiar structural names.",
            row_id_col="row_id",
            target_col="rate_per_10000_ed_visits",
            time_col="period_id",
            entity_col="jurisdiction",
            category_col="overdose_category",
            categories=("all_drugs", "all_opioids", "all_stimulants"),
        ),
        SyntheticCase(
            case_id="case_01_renamed_columns",
            description="All key columns and file names are renamed.",
            row_id_col="case_id",
            target_col="incident_rate",
            time_col="month_code",
            entity_col="region_code",
            category_col="event_type",
            categories=("signal_a", "signal_b", "signal_c"),
            layout="alternate_names",
            root_files=True,
            file_names={
                "target": "training_outcomes.csv",
                "train_covariates": "train_features.csv",
                "prediction_covariates": "prediction_features.csv",
                "sample_submission": "example_submission.csv",
            },
        ),
        SyntheticCase(
            case_id="case_02_renamed_target_only",
            description="Target and row ID are renamed while other keys remain intuitive.",
            row_id_col="case_id",
            target_col="risk_score",
            time_col="period_label",
            entity_col="site_id",
            category_col="category_name",
            categories=("minor", "moderate", "severe"),
        ),
        SyntheticCase(
            case_id="case_03_changed_period_count",
            description="Different number of train and prediction periods with non-Task-A-like period labels.",
            row_id_col="forecast_id",
            target_col="outcome_value",
            time_col="time_bucket",
            entity_col="unit_code",
            category_col="event_class",
            train_periods=27,
            pred_periods=9,
            categories=("class_a", "class_b", "class_c"),
            period_style="T",
        ),
        SyntheticCase(
            case_id="case_04_changed_category_names",
            description="Category labels are unrelated to the local Task A domain.",
            row_id_col="row_id",
            target_col="severity_index",
            time_col="month_key",
            entity_col="region_name",
            category_col="condition_type",
            categories=("alpha", "beta", "gamma", "delta"),
        ),
        SyntheticCase(
            case_id="case_05_missing_covariates",
            description="Train and prediction covariates differ and contain missing values.",
            row_id_col="record_id",
            target_col="service_rate",
            time_col="period_code",
            entity_col="location_code",
            category_col="service_type",
            categories=("basic", "advanced", "urgent"),
            missing_covariates=True,
        ),
        SyntheticCase(
            case_id="case_06_no_category_column",
            description="Panel data with time and entity but no category column.",
            row_id_col="row_id",
            target_col="demand_level",
            time_col="cycle_id",
            entity_col="facility_id",
            category_col=None,
            categories=(),
        ),
        SyntheticCase(
            case_id="case_07_no_time_column_tabular",
            description="Plain tabular regression without time or panel keys.",
            row_id_col="sample_key",
            target_col="response_value",
            time_col=None,
            entity_col=None,
            category_col=None,
            categories=(),
            no_time_tabular=True,
            root_files=True,
            file_names={
                "target": "training_table.csv",
                "train_covariates": "train_features.csv",
                "prediction_covariates": "prediction_table.csv",
                "sample_submission": "sample_submission.csv",
            },
        ),
        SyntheticCase(
            case_id="case_08_partial_description",
            description="DATA_DESCRIPTION omits entity/category/metric but files and sample submission are usable.",
            row_id_col="forecast_row",
            target_col="target_level",
            time_col="date_code",
            entity_col="area_id",
            category_col="case_type",
            categories=("minor", "major", "critical"),
            description_style="partial",
        ),
        SyntheticCase(
            case_id="case_09_vague_or_misleading_description",
            description="Description mentions files but does not clearly name the target.",
            row_id_col="ticket_id",
            target_col="future_load",
            time_col="window_label",
            entity_col="service_area",
            category_col="work_kind",
            categories=("routine", "expedite", "deferred"),
            description_style="vague",
            file_names={
                "target": "observed_history.csv",
                "train_covariates": "history_features.csv",
                "prediction_covariates": "future_features.csv",
                "sample_submission": "example_submission.csv",
            },
            root_files=True,
        ),
        SyntheticCase(
            case_id="case_10_missing_optional_text_column",
            description="Optional text-like covariate appears on only one side of train/prediction.",
            row_id_col="row_key",
            target_col="volume_index",
            time_col="report_month",
            entity_col="branch_id",
            category_col="activity_type",
            categories=("inbound", "outbound", "mixed"),
            include_text_train=True,
            include_text_pred=False,
        ),
        SyntheticCase(
            case_id="case_11_panel_lag_signal",
            description="Panel data where the target strongly depends on previous target values.",
            row_id_col="panel_row_id",
            target_col="future_rate",
            time_col="month_id",
            entity_col="region_id",
            category_col="signal_type",
            train_periods=30,
            pred_periods=6,
            categories=("alpha", "beta", "gamma"),
            panel_lag_signal=True,
        ),
        SyntheticCase(
            case_id="case_12_panel_lag_no_leakage_block",
            description="Panel validation block checks that lag features do not use validation targets.",
            row_id_col="forecast_key",
            target_col="load_index",
            time_col="period_token",
            entity_col="unit_id",
            category_col="event_group",
            train_periods=32,
            pred_periods=5,
            categories=("minor", "major"),
            panel_lag_signal=True,
        ),
        SyntheticCase(
            case_id="case_13_unseen_future_periods",
            description="Prediction periods are future date-like values unseen in training.",
            row_id_col="future_id",
            target_col="demand_score",
            time_col="service_month",
            entity_col="service_region",
            category_col="demand_class",
            train_periods=24,
            pred_periods=8,
            categories=("routine", "priority", "deferred"),
            period_style="date",
            panel_lag_signal=True,
        ),
        SyntheticCase(
            case_id="case_14_no_panel_history_possible",
            description="Plain tabular data where panel history must be disabled gracefully.",
            row_id_col="example_id",
            target_col="outcome_score",
            time_col=None,
            entity_col=None,
            category_col=None,
            categories=(),
            no_time_tabular=True,
            root_files=True,
            file_names={
                "target": "observed_training.csv",
                "train_covariates": "training_features.csv",
                "prediction_covariates": "prediction_rows.csv",
                "sample_submission": "example_submission.csv",
            },
        ),
        SyntheticCase(
            case_id="case_15_unseen_entity_in_prediction",
            description="Prediction data includes an entity not present in training history.",
            row_id_col="entity_row_id",
            target_col="capacity_value",
            time_col="time_step",
            entity_col="entity_code",
            category_col="service_group",
            train_periods=22,
            pred_periods=5,
            categories=("a", "b", "c"),
            extra_prediction_entity=True,
            panel_lag_signal=True,
        ),
        SyntheticCase(
            case_id="case_16_validation_time_multi_origin",
            description="Enough panel periods for automatic multi-origin time validation.",
            row_id_col="validation_row_id",
            target_col="forecast_value",
            time_col="period_label",
            entity_col="region_unit",
            category_col="service_class",
            train_periods=30,
            pred_periods=5,
            categories=("standard", "elevated", "critical"),
            panel_lag_signal=True,
        ),
        SyntheticCase(
            case_id="case_17_validation_time_last_block_few_periods",
            description="Few time periods should trigger last-block holdout validation.",
            row_id_col="few_period_id",
            target_col="risk_value",
            time_col="short_period",
            entity_col="area_code",
            category_col="risk_band",
            train_periods=7,
            pred_periods=3,
            categories=("low", "medium", "high"),
        ),
        SyntheticCase(
            case_id="case_18_validation_group_holdout_no_time",
            description="No time column but enough entity groups for group holdout.",
            row_id_col="group_row_id",
            target_col="group_response",
            time_col=None,
            entity_col="entity_group",
            category_col=None,
            categories=(),
            no_time_tabular=True,
        ),
        SyntheticCase(
            case_id="case_19_validation_random_holdout_tabular",
            description="Plain tabular data without time or group columns.",
            row_id_col="tabular_id",
            target_col="plain_target",
            time_col=None,
            entity_col=None,
            category_col=None,
            categories=(),
            no_time_tabular=True,
        ),
        SyntheticCase(
            case_id="case_20_block_metric_category_average",
            description="Description requests equal category block MAE.",
            row_id_col="block_row_id",
            target_col="block_target",
            time_col="block_period",
            entity_col="block_region",
            category_col="evaluation_block",
            train_periods=24,
            pred_periods=5,
            categories=("alpha", "beta", "gamma", "delta"),
            block_metric_description=True,
            panel_lag_signal=True,
        ),
        SyntheticCase(
            case_id="case_21_validation_tie_breaker",
            description="Nearly constant target values should exercise simpler-model tie breaking.",
            row_id_col="tie_row_id",
            target_col="tie_target",
            time_col=None,
            entity_col=None,
            category_col=None,
            categories=(),
            no_time_tabular=True,
            constant_target=True,
        ),
    ]


def plan_records() -> list[dict[str, Any]]:
    """Return JSON-serializable expected schema records for all stress cases."""
    records: list[dict[str, Any]] = []
    for case in get_synthetic_cases():
        records.append(
            {
                "case_id": case.case_id,
                "description": case.description,
                "expected_row_id": case.row_id_col,
                "expected_target": case.target_col,
                "expected_time": case.time_col,
                "expected_entity": [case.entity_col] if case.entity_col else [],
                "expected_category": [case.category_col] if case.category_col else [],
                "acceptable_entity_alternatives": [[case.entity_col]] if case.entity_col else [[]],
                "acceptable_category_alternatives": [[case.category_col]] if case.category_col else [[]],
                "target_nonnegative": not case.signed_target,
                "expect_panel_history_enabled": bool(case.time_col and (case.entity_col or case.category_col)),
                "expect_panel_history_safety": "pass" if case.time_col and (case.entity_col or case.category_col) else "not_applicable",
                "expected_validation_strategy": (
                    "time_multi_origin"
                    if case.time_col and case.train_periods >= 12
                    else "time_last_block"
                    if case.time_col and case.train_periods >= 4
                    else "group_holdout"
                    if case.entity_col
                    else "random_holdout"
                ),
                "expected_metric": "block_mae" if case.block_metric_description else "mae",
                "expected_block_column": case.category_col if case.block_metric_description else None,
                "expect_tie_breaker": bool(case.constant_target),
                "must_pass": True,
            }
        )
    return records


def write_plan(path: str | Path) -> Path:
    """Write the stress test plan JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"cases": plan_records()}, indent=2), encoding="utf-8")
    return out


def _case_paths(case: SyntheticCase) -> dict[str, str]:
    defaults = {
        "target": "train/target.csv",
        "train_covariates": "train/covariates.csv",
        "prediction_covariates": "val/covariates.csv",
        "sample_submission": "sample_submission.csv",
    }
    if case.root_files:
        defaults = {
            "target": "target.csv",
            "train_covariates": "train_covariates.csv",
            "prediction_covariates": "prediction_covariates.csv",
            "sample_submission": "sample_submission.csv",
        }
    defaults.update(case.file_names)
    return defaults


def _period_values(case: SyntheticCase) -> list[str]:
    total = case.train_periods + case.pred_periods
    if case.period_style == "date":
        start = pd.Timestamp("2023-01-01")
        return [(start + pd.DateOffset(months=i)).strftime("%Y-%m-%d") for i in range(total)]
    prefix = case.period_style or "P"
    return [f"{prefix}{i + 1:03d}" for i in range(total)]


def _entity_values(case: SyntheticCase) -> list[str]:
    if not case.entity_col:
        return []
    return [f"E{i + 1:02d}" for i in range(case.entity_count)]


def _panel_keys(case: SyntheticCase) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    periods = _period_values(case)
    train_periods = periods[: case.train_periods]
    pred_periods = periods[case.train_periods :]
    entities = _entity_values(case)
    categories = list(case.categories) if case.category_col else [None]

    def rows(period_list: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for period in period_list:
            for entity in entities:
                for category in categories:
                    row: dict[str, Any] = {}
                    if case.time_col:
                        row[case.time_col] = period
                    if case.entity_col:
                        row[case.entity_col] = entity
                    if case.category_col and category is not None:
                        row[case.category_col] = category
                    out.append(row)
        return out

    return rows(train_periods), rows(pred_periods)


def _key_to_effects(df: pd.DataFrame, case: SyntheticCase) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(df)
    if case.time_col and case.time_col in df.columns:
        periods = {value: i for i, value in enumerate(sorted(df[case.time_col].astype(str).unique()))}
        time_index = df[case.time_col].astype(str).map(periods).to_numpy(dtype=float)
    else:
        time_index = np.arange(n, dtype=float) / max(n, 1)
    if case.entity_col and case.entity_col in df.columns:
        entities = {value: i for i, value in enumerate(sorted(df[case.entity_col].astype(str).unique()))}
        entity_effect = df[case.entity_col].astype(str).map(entities).to_numpy(dtype=float) * 0.35
    else:
        entity_effect = np.zeros(n)
    if case.category_col and case.category_col in df.columns:
        cats = {value: i for i, value in enumerate(sorted(df[case.category_col].astype(str).unique()))}
        category_effect = df[case.category_col].astype(str).map(cats).to_numpy(dtype=float) * 0.65
    else:
        category_effect = np.zeros(n)
    return time_index, entity_effect, category_effect


def _add_features(df: pd.DataFrame, case: SyntheticCase, rng: np.random.Generator, include_text: bool) -> pd.DataFrame:
    out = df.copy()
    time_index, entity_effect, category_effect = _key_to_effects(out, case)
    out["numeric_signal_1"] = 0.4 * time_index + entity_effect + rng.normal(0, 0.2, len(out))
    out["numeric_signal_2"] = np.sin(time_index / 3.0) + category_effect + rng.normal(0, 0.15, len(out))
    out["numeric_noise"] = rng.normal(0, 1.0, len(out))
    if include_text:
        out["summary_text"] = [
            f"Synthetic operational note for row {i} with repeated context words"
            for i in range(len(out))
        ]
    return out


def _make_target(df: pd.DataFrame, case: SyntheticCase, rng: np.random.Generator) -> np.ndarray:
    time_index, entity_effect, category_effect = _key_to_effects(df, case)
    trend = 1.5 + 0.08 * time_index
    seasonal = 0.6 * np.sin(time_index / 2.0)
    cov_effect = 0.55 * pd.to_numeric(df.get("numeric_signal_1", 0), errors="coerce").fillna(0).to_numpy()
    noise = rng.normal(0, 0.25, len(df))
    y = trend + seasonal + entity_effect + category_effect + cov_effect + noise
    if not case.signed_target:
        y = np.maximum(y, 0.0)
    return y


def _make_panel_lag_target(df: pd.DataFrame, case: SyntheticCase, rng: np.random.Generator) -> np.ndarray:
    base = _make_target(df, case, rng)
    if not case.panel_lag_signal or not case.time_col:
        return base
    group_cols = [col for col in [case.entity_col, case.category_col] if col and col in df.columns]
    work = df[group_cols + [case.time_col]].copy() if group_cols else df[[case.time_col]].copy()
    work["__base"] = base
    work["__original_index"] = np.arange(len(df))
    work["__time_text"] = work[case.time_col].astype(str)
    work["__time_number"] = pd.to_numeric(work["__time_text"].str.extract(r"(\d+)(?!.*\d)", expand=False), errors="coerce")
    sort_cols = group_cols + ["__time_number", "__time_text", "__original_index"]
    y = np.zeros(len(df), dtype=float)
    grouped = work.sort_values(sort_cols, kind="mergesort").groupby(group_cols, dropna=False, sort=False) if group_cols else [(None, work.sort_values(sort_cols, kind="mergesort"))]
    for _, group in grouped:
        previous = None
        for _, row in group.iterrows():
            value = float(row["__base"])
            if previous is not None:
                value = 0.55 * previous + 0.45 * value + rng.normal(0, 0.08)
            y[int(row["__original_index"])] = max(0.0, value) if not case.signed_target else value
            previous = y[int(row["__original_index"])]
    return y


def _make_tabular_case(case: SyntheticCase, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n_train = 180
    n_pred = 45
    train_cov = pd.DataFrame(
        {
            case.row_id_col: [f"tr_{i:04d}" for i in range(n_train)],
            "numeric_signal_1": rng.normal(0, 1, n_train),
            "numeric_signal_2": rng.normal(0, 1, n_train),
            "segment_label": rng.choice(["s1", "s2", "s3"], n_train),
        }
    )
    pred_cov = pd.DataFrame(
        {
            case.row_id_col: [f"pr_{i:04d}" for i in range(n_pred)],
            "numeric_signal_1": rng.normal(0, 1, n_pred),
            "numeric_signal_2": rng.normal(0, 1, n_pred),
            "segment_label": rng.choice(["s1", "s2", "s3", "s4"], n_pred),
        }
    )
    if case.entity_col:
        train_cov[case.entity_col] = rng.choice([f"G{i:02d}" for i in range(max(8, case.entity_count))], n_train)
        pred_cov[case.entity_col] = rng.choice([f"G{i:02d}" for i in range(max(8, case.entity_count))], n_pred)
    train_target = train_cov[[case.row_id_col]].copy()
    train_target[case.target_col] = (
        2.0
        + 0.8 * train_cov["numeric_signal_1"]
        - 0.35 * train_cov["numeric_signal_2"]
        + train_cov["segment_label"].map({"s1": 0.0, "s2": 0.7, "s3": 1.4}).fillna(0)
        + rng.normal(0, 0.2, n_train)
    )
    if case.constant_target:
        train_target[case.target_col] = 3.0
    if not case.signed_target:
        train_target[case.target_col] = train_target[case.target_col].clip(lower=0)
    sample = pred_cov[[case.row_id_col]].copy()
    sample[case.target_col] = 0.0
    return train_target, train_cov, pred_cov, sample


def _make_panel_case(case: SyntheticCase, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_keys, pred_keys = _panel_keys(case)
    train_base = pd.DataFrame(train_keys)
    pred_base = pd.DataFrame(pred_keys)

    if case.extra_prediction_entity and case.entity_col:
        extra = pred_base.iloc[: max(1, len(case.categories) or 1)].copy()
        extra[case.entity_col] = "E99"
        pred_base = pd.concat([pred_base, extra], ignore_index=True)

    train_cov = _add_features(train_base, case, rng, include_text=case.include_text_train)
    pred_cov = _add_features(pred_base, case, rng, include_text=case.include_text_pred)
    train_target = train_base.copy()
    train_target[case.target_col] = _make_panel_lag_target(train_cov, case, rng)
    sample = pred_base.copy()
    sample.insert(0, case.row_id_col, [f"r_{i:05d}" for i in range(len(sample))])
    sample[case.target_col] = 0.0

    if case.missing_covariates:
        if "numeric_signal_2" in pred_cov.columns:
            pred_cov = pred_cov.drop(columns=["numeric_signal_2"])
        pred_cov["prediction_only_signal"] = rng.normal(0, 1, len(pred_cov))
        for frame in [train_cov, pred_cov]:
            if "numeric_signal_1" in frame.columns:
                missing_idx = frame.sample(frac=0.08, random_state=13).index
                frame.loc[missing_idx, "numeric_signal_1"] = np.nan

    return train_target, train_cov, pred_cov, sample


def _description_text(case: SyntheticCase, paths: dict[str, str]) -> str:
    submission_columns = [case.row_id_col]
    if case.time_col:
        submission_columns.append(case.time_col)
    if case.entity_col:
        submission_columns.append(case.entity_col)
    if case.category_col:
        submission_columns.append(case.category_col)
    submission_columns.append(case.target_col)

    if case.description_style == "partial":
        return f"""# Synthetic DATA_DESCRIPTION

This is a synthetic local stress-test dataset.

- Training file: `{paths['target']}`
- Training covariates file: `{paths['train_covariates']}`
- Prediction covariates file: `{paths['prediction_covariates']}`
- Sample submission file: `{paths['sample_submission']}`
- Row ID column: `{case.row_id_col}`
- Target column: `{case.target_col}`
- Submission columns are: {', '.join(submission_columns)}
- Time column may be `{case.time_col}`.

The held-out target is not included in prediction covariates.
"""

    if case.description_style == "vague":
        return f"""# Synthetic DATA_DESCRIPTION

The analysis should use `{paths['target']}` together with `{paths['train_covariates']}` for historical examples.
Future records are in `{paths['prediction_covariates']}`.
Use `{paths['sample_submission']}` as the required output shape.

The first column of the example submission is the row identifier. Fill the final numeric placeholder column with predictions.
Some wording here intentionally avoids naming the prediction column directly.
Metric: MAE.
"""

    maybe_category = f"- Category column: `{case.category_col}`\n" if case.category_col else ""
    maybe_entity = f"- Entity column: `{case.entity_col}`\n" if case.entity_col else ""
    maybe_time = f"- Time column: `{case.time_col}`\n" if case.time_col else ""
    metric_line = "- Metric: block-averaged MAE with equal contribution from each category block.\n" if case.block_metric_description else "- Metric: MAE\n"
    return f"""# Synthetic DATA_DESCRIPTION

This is a synthetic local stress-test dataset for the Award B pipeline.

- Training file: `{paths['target']}`
- Training covariates file: `{paths['train_covariates']}`
- Prediction covariates file: `{paths['prediction_covariates']}`
- Sample submission file: `{paths['sample_submission']}`
- Row ID column: `{case.row_id_col}`
- Target column: `{case.target_col}`
{maybe_time}{maybe_entity}{maybe_category}- Submission columns are: {', '.join(submission_columns)}
{metric_line}

The validation targets are hidden. Do not use external data.
"""


def generate_synthetic_case(case: SyntheticCase, output_root: str | Path, seed: int = 42) -> Path:
    """Generate one synthetic stress dataset and return its directory."""
    root = Path(output_root) / case.case_id
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed + sum(ord(ch) for ch in case.case_id))
    paths = _case_paths(case)
    if case.no_time_tabular:
        train_target, train_cov, pred_cov, sample = _make_tabular_case(case, rng)
    else:
        train_target, train_cov, pred_cov, sample = _make_panel_case(case, rng)

    for key, df in [
        ("target", train_target),
        ("train_covariates", train_cov),
        ("prediction_covariates", pred_cov),
        ("sample_submission", sample),
    ]:
        file_path = root / paths[key]
        file_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(file_path, index=False)

    (root / "DATA_DESCRIPTION.md").write_text(_description_text(case, paths), encoding="utf-8")
    return root


def generate_all_synthetic_datasets(output_root: str | Path, seed: int = 42) -> list[Path]:
    """Generate all required stress datasets."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    return [generate_synthetic_case(case, root, seed=seed) for case in get_synthetic_cases()]
