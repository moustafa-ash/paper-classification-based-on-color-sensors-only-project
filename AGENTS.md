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
- Use the [312 raw training scans](data/data_raw/training_scans.csv) to reproduce the historical EDA and cleaning. This file already includes the [250 original scans](data/data_raw/paper_scans.csv) and [62 extra scans](data/data_raw/paper_scans_train_2026-12-14.csv). Use the [verified 451-scan development bundle](docs/research/evaluation-handoff.md) for final EDA, preprocessing and model selection. Keep checks specific to the dataset version.
- Reserve `data/data_clean/` for outputs of the documented cleaning process. Combining batches and correcting a color spelling leave the scans at the raw stage. Keep corrections and other audit records in [data/audit/](data/audit/). See the [source mapping](README.md#dataset) and [color correction log](data/audit/paper_scans_train_corrections.csv).
- Keep intentional scans of different spots on a sheet. Use timestamps and readings to investigate duplicate records. Review unusual readings within each class and retain plausible observations. Treat the RGB-sum-to-clear interval of 0.85–1.15 as a descriptive check for this collection. Document any exclusions separately.
- Retain the original 250 scans when checking for missing metadata. Leave their sheet IDs and colors blank unless collection records establish a row-level match. CSV order, runs of the same class, and sensor thresholds cannot establish sheet identity or surface color.

## Collect independent sheets

- Use the [training logger](scripts/data_collection/log_scans.py) for additional development data and the [test logger](scripts/data_collection/log_test_scans.py) for newly purchased sheets eligible for the holdout. The frozen manifest determines which whole sheets are reserved for evaluation. Give each physical sheet a globally unique ID. Reuse it for every spot on that sheet, even when the surface color changes. Record the observed color of each spot.
- Aim for about ten positions per sheet under consistent lighting and sensor distance. Prioritize additional independent sheets. Include several colors of craft paper and record which test colors were seen during training.
- Check for overlap across all collectors' IDs before combining batches. Archive only new scans from the local logs. Keep held-out readings out of exploratory training analysis, preprocessing decisions and model selection.

## Evaluate with the sensor inputs

- Use only `red_hz`, `green_hz`, `blue_hz`, `clear_hz`, and features derived from those readings as predictors. Reserve `class` for the target. Keep `color`, `timestamp`, `sheet_id`, and collection order out of the feature matrix. Use metadata only for auditing or constructing splits.
- Keep every scan of a known physical sheet in the same partition and validation fold. Choose group-aware validation and stratify by class where feasible. If sheet identities cannot be recovered, identify row-based results as scan-level estimates and explain the risk of correlated scans. Claims about unseen sheets require independent-sheet evidence.
- Set aside a final test set before model selection. Give developers the verified development bundle and keep the raw collection, test measurements and full collection QA audit with the evaluation owner. Use the fixed development folds for all primary comparisons. Fit the entire preprocessing pipeline, including learned imputers, scalers, feature selection and any resampling, on each fold's training data only. Apply the fitted transformations to its validation data. After selection, refit on the full development partition for the final evaluation.
- Start with a majority-class baseline and a simple model. Record the input features, split and fold assignments, random seeds, preprocessing steps, model settings, dependency versions, and dataset version for each run.
- Report accuracy, macro F1, per-class precision, recall and F1, and a labeled confusion matrix with class counts. Compare the contribution of overall signal intensity and relative color channels. Consider whether surface finish or collection conditions could explain the result, and state which effects the data can distinguish.

## Compare class imbalance strategies

The 451 development scans range from 51 glossy paper scans to 131 colored craft paper scans. Compare the following approaches with the same classifier, input features, validation folds and seeds where supported. Use validation macro F1 as the primary comparison and inspect per-class recall, especially for glossy paper.

1. **Unmodified baseline.** Train on the observed class distribution with equal weight per scan.
2. **Class weights.** Calculate class weights from each training fold and record the weighting rule.
3. **SMOTE.** Interpolate within each minority class using neighbors from that training fold. Record the sampling targets, scaling and neighbor count. Check that each class being oversampled has enough training examples for the chosen neighbor count.
4. **Gaussian noise.** Estimate channel variation from repeated measurements of a fixed spot under controlled conditions using training data only. Scans from different positions also capture material variation. If calibration data are unavailable, label assumed noise levels as exploratory. Record the noise parameters and reject nonpositive or nonfinite simulated frequencies.

Apply augmentation only to the training portion of each fold, after splitting. Recompute derived features from augmented frequencies. Keep validation and final test sets entirely real, at their observed class frequencies. Track real and synthetic counts separately. Synthetic rows add no independent sheets. After selection, refit the chosen pipeline on the full development set and evaluate once on the independent test set.

## Make work reproducible

- Give notebooks numbered, descriptive names and verify that they run from top to bottom in a fresh kernel. Use relative paths and reuse the fitted preprocessing and model pipeline for evaluation.
- Save metrics and run records under [`results/`](results/) and paper figures under [`images/figures/`](images/figures/). Record unsuccessful experiments and link reported figures and tables to their run, dataset version, and Git commit.
- Save each notebook figure before displaying it, using a descriptive notebook-prefixed filename, a 300 DPI PNG and a vector PDF in `images/figures/`. Identify the cohort and any selected fold in its caption. Update the [research figure index](docs/research/figure-index.md) when figures are added.
- Put the paper under [`docs/research/`](docs/research/) and follow the IEEE conference template linked in the README. Number citations in order of first appearance. Place figure captions below figures and table titles above tables.
- Describe the apparatus, class definitions, sample collection, evaluation, results, biases, and limits on generalization. Answer the research question within the conditions tested and base each claim on the recorded evidence.
