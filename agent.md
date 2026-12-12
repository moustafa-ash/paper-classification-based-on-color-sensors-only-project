# Team and agent working guide

**Research question:** Is a color sensor enough to classify paper types?

Read the [README](README.md) for the hardware, dataset, and team assignments. Apply these rules to every contribution by a teammate or coding agent.

## Coordinate work

1. Identify the assigned owner and the deliverable before starting. Coordinate work that overlaps another teammate's files or decisions.
2. Branch from current `main` for each task. Keep commits focused and use messages that describe the changes. Preserve teammates' work and coordinate before replacing or reverting it.
3. Open a pull request with the purpose, files or data changed, and checks run. For an experiment, include the dataset version, split, and result location. Obtain Moustafa Mohamed's review before merging into `main`.

## Keep a traceable dataset

- Treat [`data/data_raw/`](data/data_raw/) as immutable. Write cleaned outputs to [`data/data_clean/`](data/data_clean/) and derived data to [`data/data_preprocessed/`](data/data_preprocessed/).
- Preserve the source and units of each reading. Log each exclusion, label correction, and transformation with a source-row reference, the reason, and the rule or parameters used. Record the dataset version and row counts before and after changes.
- Check missing values, duplicate rows, outliers, class balance, and measurement consistency. Verify whether duplicate readings are repeats or recording errors before removing them. Record unverified metadata as unknown and include only observations and results supported by records.
- The starter CSV contains 250 scans. Physical-sheet identities are unknown. Recover them from collection records if possible and document any unresolved gaps.

## Evaluate with the sensor inputs

- Use only `red_hz`, `green_hz`, `blue_hz`, `clear_hz`, and features derived from those readings as predictors. Reserve `class` for the target. Keep timestamps, collection order, and identifiers out of the feature matrix. Use such metadata only for auditing or constructing splits.
- Keep every scan of a known physical sheet in the same partition and validation fold. Choose group-aware validation and stratify by class where feasible. If sheet identities cannot be recovered, identify row-based results as scan-level estimates and explain the risk of correlated scans. Claims about unseen sheets require independent-sheet evidence.
- Set aside a final test set before model selection. Use cross-validation on the training partition with a fixed split for all comparisons. Fit the entire preprocessing pipeline, including learned imputers, scalers, feature selection, and any resampling, on each fold's training data only. Apply the fitted transformations to its validation data. After selection, refit on the full training partition and use the held-out set for the final evaluation.
- Start with a majority-class baseline and a simple model. Record the input features, split and fold assignments, random seeds, preprocessing steps, model settings, dependency versions, and dataset version for each run.
- Report accuracy, macro F1, per-class precision, recall and F1, and a labeled confusion matrix with class counts. Compare the contribution of overall signal intensity and relative color channels. Consider whether surface finish or collection conditions could explain the result, and state which effects the data can distinguish.

## Make work reproducible

- Give notebooks numbered, descriptive names and verify that they run from top to bottom in a fresh kernel. Use relative paths and reuse the fitted preprocessing and model pipeline for evaluation.
- Save metrics and run records under [`results/`](results/) and paper figures under [`images/figures/`](images/figures/). Record unsuccessful experiments and link reported figures and tables to their run, dataset version, and Git commit.
- Put the paper under [`docs/research/`](docs/research/) and follow the IEEE conference template linked in the README. Number citations in order of first appearance. Place figure captions below figures and table titles above tables.
- Describe the apparatus, class definitions, sample collection, evaluation, results, biases, and limits on generalization. Answer the research question within the conditions tested and base each claim on the recorded evidence.
