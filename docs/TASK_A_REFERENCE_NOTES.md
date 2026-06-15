# Task A Reference Notes

Task A materials are used only as development references for designing a generic Award B pipeline. They are not part of the final Award B agent logic.

Useful lessons from Task A:

- Build a schema-first pipeline before modeling.
- Use time-aware validation when the task has temporal structure.
- Keep feature engineering fold-safe and avoid target leakage.
- Run submission sanity checks before final output.
- Use report-driven diagnostics to record assumptions, risks, and validation results.

Do not hard-code:

- overdose categories;
- jurisdictions;
- period IDs;
- target name;
- exact file names;
- final Award A model weights.

Award B must infer the task from the held-out dataset and `data/DATA_DESCRIPTION.md`.
