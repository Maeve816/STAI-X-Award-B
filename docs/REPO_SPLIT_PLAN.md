# Repository Split Plan

This folder will later be moved to a separate Award B repository. The current parent repository remains dedicated to Award A.

Before moving or tagging the Award B repository:

1. Remove `local_dev/` or verify it is absent from the repository.
2. Confirm `data/` is empty except for `.gitkeep`.
3. Review `README.md` for compliance language.
4. Review `CLAUDE.md` for current operating instructions.
5. Run smoke tests and any submission validation checks.
6. Confirm no official data files are tracked.
7. Tag the final repository as `award-b-submission`.

After the split, keep Award A notebooks, scripts, submissions, and data in the original repository.
