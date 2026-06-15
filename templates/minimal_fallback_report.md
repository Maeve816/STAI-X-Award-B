# Award B Analysis Report

## Executive Summary

Fallback report generation was used.

## Schema

The pipeline inferred the row ID, target, and available structural columns from the data description, files, and sample submission.

## Model

The pipeline used the minimal CPU-friendly Award B model zoo and selected the safest available prediction.

## Submission Checks

The pipeline attempted to validate row count, exact columns, row ID alignment, duplicate IDs, and finite predictions.

## Limitations

This fallback report is intentionally short. See `report_context.json` and pipeline logs for richer diagnostic details.
