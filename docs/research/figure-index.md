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

## Model Selection

Source: [06_Model_Selection.ipynb](../../notebooks/06_Model_Selection.ipynb).
Dataset: December 16, 2026 frozen development partition, 451 scans.
Results use the five fixed development validation folds.

| Draft caption | Files |
| --- | --- |
| Mean validation Macro F1 and standard deviation of the nine baseline classifiers using raw sensor features. | [PNG](../../images/figures/06_baseline_model_comparison.png) · [PDF](../../images/figures/06_baseline_model_comparison.pdf) |
| Mean validation Macro F1 across classifiers and predefined feature sets under baseline training. | [PNG](../../images/figures/06_feature_comparison.png) · [PDF](../../images/figures/06_feature_comparison.pdf) |
| Random Forest mean validation Macro F1 under four class imbalance strategies using combined and clear-normalized features. | [PNG](../../images/figures/06_imbalance_strategy_comparison.png) · [PDF](../../images/figures/06_imbalance_strategy_comparison.pdf) |
| Out-of-fold confusion matrix for the leading shortlisted configuration, covering all 451 real development scans. | [PNG](../../images/figures/06_leading_configuration_confusion.png) · [PDF](../../images/figures/06_leading_configuration_confusion.pdf) |

Run record: [model_selection_run.json](../../results/model_selection/model_selection_run.json).

These results are development-validation estimates. No
independent test measurements were used during model selection.

## Hyperparameter tuning

Source: [07_Hyperparameter_Tuning.ipynb](../../notebooks/07_Hyperparameter_Tuning.ipynb).
Dataset: December 16, 2026 frozen development partition, 451 real scans.
The [reference tuning run](../../results/hyperparameter_tuning/tuning_run.json)
and [figure hashes](../../results/hyperparameter_tuning/figure_refinement_run.json)
are recorded in commit `2533ef1d7fc43c7c9ef19cbf81dd5e6872f7232b`.

| Caption | Files |
| --- | --- |
| Mean five-fold development macro F1 for the original and best tuned trial for each candidate. | [PNG](../../images/figures/07_baseline_vs_tuned.png) · [PDF](../../images/figures/07_baseline_vs_tuned.pdf) |
| Successful tuning trials by candidate. Diamonds mark the best trial per candidate. | [PNG](../../images/figures/07_hyperparameter_search.png) · [PDF](../../images/figures/07_hyperparameter_search.pdf) |
| Macro F1 on each frozen development fold for each candidate’s best trial. | [PNG](../../images/figures/07_validation_fold_consistency.png) · [PDF](../../images/figures/07_validation_fold_consistency.pdf) |
| Pooled out-of-fold precision, recall and F1 for the selected pipeline. | [PNG](../../images/figures/07_selected_per_class_metrics.png) · [PDF](../../images/figures/07_selected_per_class_metrics.pdf) |

## Independent evaluation

Source: the one-time custodian evaluation of C03-T03 at merged code revision
`4cedecfe66c98464b8c7ed4c6371da11e9135753`. Dataset: December 16, 2026 frozen
independent partition, 80 real scans on 11 sheets. The [paper](paper.tex)
uses the following vector figures. [Regeneration instructions](../../results/evaluation/README.md)
use completed aggregate outputs.

| Caption | Files |
| --- | --- |
| Mean development-fold accuracy and macro F1 beside pooled scores on 80 independent scans. | [PNG](../../images/figures/08_development_vs_independent.png) · [PDF](../../images/figures/08_development_vs_independent.pdf) |
| Independent confusion matrix for 80 scans, with actual labels as rows. | [PNG](../../images/figures/08_independent_confusion_matrix.png) · [PDF](../../images/figures/08_independent_confusion_matrix.pdf) |
| Independent precision, recall, and F1 by paper class. | [PNG](../../images/figures/08_independent_per_class.png) · [PDF](../../images/figures/08_independent_per_class.pdf) |
| Accuracy and correct scan counts for each of the 11 held-out sheets. | [PNG](../../images/figures/08_independent_per_sheet.png) · [PDF](../../images/figures/08_independent_per_sheet.pdf) |

## Locked model structure

Regenerate with `python -m scripts.plot_locked_model` using the pinned modeling environment. The script checks the locked C03-T03 model hash and reads the verified December 16 development partition (451 scans). The decision grid uses synthetic combinations of clear frequency and red proportion at the green-proportion quartiles of that partition. The structural plots describe the fitted model.

| Caption | Files |
| --- | --- |
| Decision regions of C03-T03 at three fixed green proportions. | [PNG](../../images/figures/09_selected_model_decision_regions.png) · [PDF](../../images/figures/09_selected_model_decision_regions.pdf) |
| Depths, initial split features and impurity-based importance of the 200 fitted trees. | [PNG](../../images/figures/09_selected_forest_structure.png) · [PDF](../../images/figures/09_selected_forest_structure.pdf) |
| First three levels of the first fitted decision tree, with standardized features. | [PNG](../../images/figures/09_selected_forest_example_tree.png) · [PDF](../../images/figures/09_selected_forest_example_tree.pdf) |
