# Notebook figure index

These captions describe the current notebook outputs for use when writing the paper. Each figure has a 300 DPI PNG and a vector PDF. Rerunning a notebook replaces its matching files. When including a figure in the paper, record its generating Git commit and run alongside the dataset version and confirm the caption matches the generated output.

## Initial EDA

Source: [01_initial_eda.ipynb](../../notebooks/01_initial_eda.ipynb). Dataset: December 14, 2026 raw training snapshot, 312 scans.

| Draft caption | Files |
| --- | --- |
| Training scan counts by paper class in the historical 312-scan snapshot. | [PNG](../../images/figures/01_training_class_counts.png) · [PDF](../../images/figures/01_training_class_counts.pdf) |
| Raw sensor frequency distributions by paper class in the historical 312-scan snapshot. | [PNG](../../images/figures/01_raw_sensor_distributions.png) · [PDF](../../images/figures/01_raw_sensor_distributions.pdf) |

## Final EDA

Source: [03_final_eda.ipynb](../../notebooks/03_final_eda.ipynb). Dataset: December 16, 2026 frozen development partition, 451 scans. The original 250 scans have unknown sheet IDs.

| Draft caption | Files |
| --- | --- |
| Development scan counts by class, separated by recorded and unknown sheet ID. | [PNG](../../images/figures/03_development_sheet_coverage.png) · [PDF](../../images/figures/03_development_sheet_coverage.pdf) |
| Development sensor frequency distributions by paper class. | [PNG](../../images/figures/03_development_sensor_distributions.png) · [PDF](../../images/figures/03_development_sensor_distributions.pdf) |
| Development red, green, blue and RGB-sum frequencies relative to clear frequency by paper class. | [PNG](../../images/figures/03_development_channel_ratios.png) · [PDF](../../images/figures/03_development_channel_ratios.pdf) |

The notebook can also export a development-versus-test comparison after the evaluation owner records final metrics and enables the existing final-evaluation switch. Add that figure and its provenance here when it is generated.

## Preprocessing

Source: [04_Preprocessing.ipynb](../../notebooks/04_Preprocessing.ipynb). Dataset: the December 16 frozen development partition, with fold 1 held out for validation.

| Draft caption | Files |
| --- | --- |
| Unscaled, standard, min-max and robust scaling of the combined feature set using fold 1 training data. | [PNG](../../images/figures/04_fold_1_scaling_comparison.png) · [PDF](../../images/figures/04_fold_1_scaling_comparison.pdf) |

## Augmentation

Source: [05_Data_Augmentation.ipynb](../../notebooks/05_Data_Augmentation.ipynb). Dataset: December 16 frozen development partition, 451 scans. Strategy examples use fold 1 training data.

| Draft caption | Files |
| --- | --- |
| Observed development scan counts by paper class. | [PNG](../../images/figures/05_development_class_counts.png) · [PDF](../../images/figures/05_development_class_counts.pdf) |
| Fold 1 training class counts under the baseline, class weights, SMOTE and Gaussian noise strategies. | [PNG](../../images/figures/05_fold_1_class_distribution.png) · [PDF](../../images/figures/05_fold_1_class_distribution.pdf) |
| Real and synthetic sample counts for fold 1 training under each imbalance strategy. | [PNG](../../images/figures/05_fold_1_real_synthetic_counts.png) · [PDF](../../images/figures/05_fold_1_real_synthetic_counts.pdf) |

Gaussian noise levels are exploratory assumptions in the absence of fixed-spot calibration. Synthetic samples add no independent sheets.
