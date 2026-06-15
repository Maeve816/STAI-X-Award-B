# Schema Inference Specification

Schema inference combines `DATA_DESCRIPTION.md` hints with discovered table schemas.

It identifies:

- sample submission table;
- training target table;
- prediction/validation table;
- row ID column;
- target column;
- time-like column;
- entity columns;
- category or block columns;
- join key candidates;
- numeric, categorical, text-like, and path-like feature columns.

Allowed generic heuristics include common ID names, target-like names such as `target`, `label`, `value`, `rate`, and `response`, and time-like names containing `period`, `date`, `month`, `year`, or `timestamp`.

Entity/category inference is intentionally best-effort. It should help feature construction and reporting without requiring any specific challenge domain.

The inference output is JSON-serializable and saved as `schema_inference.json` during each run.
