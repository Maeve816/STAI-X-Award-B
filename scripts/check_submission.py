"""Generic two-column submission checks for the Award B pipeline."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd


def check_submission(submission_path: Path, sample_submission_path: Path) -> list[str]:
    errors: list[str] = []
    if not submission_path.exists():
        return [f"Submission file does not exist: {submission_path}"]
    if not sample_submission_path.exists():
        return [f"Sample submission file does not exist: {sample_submission_path}"]

    sample = pd.read_csv(sample_submission_path)
    submission = pd.read_csv(submission_path)

    if submission.shape[1] != 2:
        errors.append(f"Submission must have exactly two columns; found {submission.shape[1]}.")
    if len(submission) != len(sample):
        errors.append("Submission row count does not match sample submission row count.")
    if sample.empty or len(sample.columns) == 0:
        errors.append("Sample submission has no header.")
        return errors
    if len(submission.columns) < 2:
        return errors

    row_id_column = submission.columns[0]
    target_column = submission.columns[1]
    if row_id_column not in sample.columns:
        errors.append(f"Submission row ID column `{row_id_column}` is not present in sample submission.")
    else:
        if not submission[row_id_column].equals(sample[row_id_column]):
            errors.append("Submission row IDs do not match sample submission order.")
        duplicate_count = int(submission[row_id_column].duplicated().sum())
        if duplicate_count:
            errors.append(f"Submission contains {duplicate_count} duplicated row IDs.")

    numeric_predictions = pd.to_numeric(submission[target_column], errors="coerce")
    if numeric_predictions.isna().any():
        errors.append(f"Prediction column `{target_column}` contains non-numeric or missing values.")
    if not all(math.isfinite(float(value)) for value in numeric_predictions.dropna()):
        errors.append(f"Prediction column `{target_column}` contains non-finite values.")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Check a submission against a sample submission.")
    parser.add_argument("--submission", required=True, help="Path to submission CSV.")
    parser.add_argument("--sample-submission", required=True, help="Path to sample submission CSV.")
    args = parser.parse_args()

    errors = check_submission(Path(args.submission), Path(args.sample_submission))
    if errors:
        print("Submission checks failed:")
        for error in errors:
            print(f" - {error}")
        return 1

    print("Submission checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
