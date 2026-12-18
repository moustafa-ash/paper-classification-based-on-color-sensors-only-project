const charts = [
  ["Development sheet coverage", "03_development_sheet_coverage.png", "Development scans by class and recorded sheet identity."],
  ["Development sensor distributions", "03_development_sensor_distributions.png", "Sensor frequencies by paper class on 451 development scans."],
  ["Color channel ratios", "03_development_channel_ratios.png", "Development channel ratios by paper class."],
  ["Preprocessing scaling", "04_fold_1_scaling_comparison.png", "Scaling comparison using development fold 1."],
  ["Class balance", "05_development_class_counts.png", "Observed development scans by class."],
  ["Augmentation strategies", "05_fold_1_class_distribution.png", "Fold 1 training distribution for baseline, weights, SMOTE and Gaussian noise."],
  ["Real and synthetic training", "05_fold_1_real_synthetic_counts.png", "Real and synthetic fold 1 training counts. Synthetic scans add no independent sheets."],
  ["Baseline model comparison", "06_baseline_model_comparison.png", "Five-fold development validation scores for baseline classifiers."],
  ["Feature comparison", "06_feature_comparison.png", "Development validation scores across feature sets."],
  ["Imbalance strategy comparison", "06_imbalance_strategy_comparison.png", "Development validation comparisons of imbalance strategies."],
  ["Model tuning", "07_baseline_vs_tuned.png", "Mean development macro F1 before and after tuning."],
  ["Tuning search", "07_hyperparameter_search.png", "Successful trials by candidate."],
  ["Validation fold consistency", "07_validation_fold_consistency.png", "Macro F1 across the five development folds."],
  ["Development per-class performance", "07_selected_per_class_metrics.png", "Pooled development out-of-fold class metrics."],
  ["Development and independent results", "08_development_vs_independent.png", "Development fold means and pooled independent scan metrics describe different cohorts."],
  ["Independent confusion matrix", "08_independent_confusion_matrix.png", "Independent scan counts, actual class in rows."],
  ["Independent per-class performance", "08_independent_per_class.png", "Precision, recall and F1 on 80 independent scans."],
  ["Independent sheet performance", "08_independent_per_sheet.png", "Accuracy on each of 11 independent sheets."],
  ["Selected model decision boundaries", "09_selected_model_decision_regions.png", "Locked C03-T03 predictions across clear frequency and red proportion at three fixed green proportions (development quartiles). The grid is synthetic and may include combinations absent from observed scans."],
  ["Random Forest structure", "09_selected_forest_structure.png", "Counts of fitted tree depths and first split features, plus impurity-based feature importance across all 200 trees."],
  ["Example fitted decision tree", "09_selected_forest_example_tree.png", "Tree 1 of the 200-tree forest, displayed through its first three levels using standardized feature thresholds."]
];
const select = document.querySelector("#chart");
const figure = document.querySelector("#figure");
const caption = document.querySelector("#caption");
for (const [index, chart] of charts.entries()) select.add(new Option(chart[0], index));
function showChart() { const [title, file, description] = charts[select.value]; figure.src = "/figures/" + file; figure.alt = title; caption.textContent = description; }
select.addEventListener("change", showChart);
showChart();
