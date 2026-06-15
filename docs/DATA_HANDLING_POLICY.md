# Data Handling Policy

The final Award B repository must have an empty `data/` directory at submission time except for `.gitkeep`.

During evaluation, organizers populate `data/` and add `data/DATA_DESCRIPTION.md`. The agent must read the provided files at runtime and must not rely on locally copied Award A data.

The `local_dev/` folder may contain local copies of Award A data for development only. It must not be committed, pushed, tagged, or included in the final Award B repository. The final Award B repository must have an empty `data/` directory.

Do not commit official competition data. Do not place official data in tracked documentation. Do not copy official data outside this local repository.

The pipeline must not use external data unless the competition rules explicitly allow it. The default policy is to use only the files provided in `data/`.

The pipeline must not use hidden target labels, validation labels not intended for training, or any information that would leak evaluation targets. All joins and feature generation should be checked for leakage before final modeling.
