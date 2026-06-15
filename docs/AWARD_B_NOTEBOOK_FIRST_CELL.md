## Award B Submission

**Team info**
| Legal name | Affiliation | Institutional email | Kaggle username |
|---|---|---|---|
| [Name 1] | [University / Company / Independent] | [email] | [kaggle_user] |
| [Name 2] | [University / Company / Independent] | [email] | [kaggle_user] |
| [Name 3] | [University / Company / Independent] | [email] | [kaggle_user] |
| [Name 4] | [University / Company / Independent] | [email] | [kaggle_user] |

**Registered team name:** [RegisteredTeamName]

**GitHub repository:** https://github.com/[org]/[repo]

**Agent Design and Architecture:**

| Component | What it does |
|---|---|
| Brain / LLM | Claude Sonnet 4.6 in Claude Code orchestrates the analysis from the single official prompt, reads the dataset description, decides the appropriate pipeline mode, and verifies outputs. |
| Memory | Persistent project guidance in `CLAUDE.md`, repository documentation, templates, and committed Python modules. No hidden target labels or external data are stored. |
| Planning | The agent decomposes the task into data discovery, `DATA_DESCRIPTION.md` parsing, schema inference, data inspection, validation design, feature construction, small-model training, submission generation, report generation, and output checks. |
| Action | The agent invokes committed Python scripts, primarily `scripts/run_award_b.py`, plus optional checkers such as `scripts/check_submission.py` and `scripts/check_report.py`. |
| Execution | The pipeline runs in the standard Claude Code environment under Award B constraints: no local GPU, no human intervention after the initial prompt, and lightweight CPU-friendly dependencies. |
| Observation | The agent checks that `submission.csv` and `report.pdf` exist at the repo root, validates the two-column submission schema, verifies row ID alignment and finite predictions, and reviews the generated report for required sections. |

The Award B pipeline is designed as a general autonomous data-analysis system rather than an overdose-specific model. It reads `data/DATA_DESCRIPTION.md`, infers the task schema, runs a small CPU-friendly model zoo with robust fallbacks, writes a valid `submission.csv`, and generates a structured `report.pdf` explaining the analysis.

All bracketed team and repository fields should be completed before final submission.
