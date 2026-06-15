# Clean Workspace Policy

Award B generated outputs go under `award_b_workspace/reports/` during local development.

The final Award B `data/` directory must remain empty at submission time except for `.gitkeep`. Organizers will populate `data/` during official evaluation.

Do not commit official competition data. Do not copy Award A data into the Award B final `data/` directory.

Do not add large model artifacts, cache folders, neural model checkpoints, image embeddings, or external datasets.

Do not hard-code Task A logic in Award B source code. Local Task A file names may appear only in local dry-run documentation and templates.

The model zoo is intentionally small for stage 1-3: global mean, simple sklearn baselines, and a conservative blend. Stronger validation and models can be added later if they remain CPU-friendly and generic.
