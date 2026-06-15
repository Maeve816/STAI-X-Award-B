# DATA_DESCRIPTION Parser Specification

The Award B parser reads a free-form markdown `DATA_DESCRIPTION.md` and extracts best-effort task hints. It is heuristic-based because the official description may not follow a strict schema.

The parser extracts:

- files mentioned in markdown;
- likely training, covariate, prediction, and sample submission files;
- target column;
- row ID column;
- required submission columns;
- metric hints;
- time, entity, and category column hints;
- warnings about hidden targets or incomplete descriptions.

The parser does not require Task A field names. It uses generic patterns such as "target", "row id", "submission columns", `*.csv`, `*.parquet`, and common metric names such as MAE.

If a field cannot be inferred confidently, the parser leaves it as `None` and schema inference attempts a second pass from actual table columns.
