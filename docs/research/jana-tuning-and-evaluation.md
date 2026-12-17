# Hyperparameter tuning and final evaluation — Jana Bassem

## Status and scope

This contribution extends Farida Mohamed's six shortlisted model configurations
without modifying her scripts, results, notebooks, tests or research figures.
It trains exclusively on an isolated, verified December 16 development bundle.
The 80 independent readings are reserved for the authorized evaluation owner.

### Method

- Freeze the actual machine-readable shortlist and preserve each model, feature
  set, scaling method and imbalance strategy.
- Compare up to 24 deterministic parameter configurations per candidate,
  including the existing estimator parameters. The search covers the listed
  values of every investigated hyperparameter before adding seeded combinations.
- Train five fresh models per trial on the four remaining frozen folds. Run
  training-only augmentation and derive features after augmentation. Fit scaling
  only to training data. Use original real observations for validation.
- Compute training-fold class weights using the existing helper. Gradient
  Boosting receives observation weights at fit time; it has no constructor
  class-weight parameter.
- Rank by mean Macro F1, then sample SD across folds, glossy recall, accuracy and
  stable trial ID. Report all fold results, failures, and both the original and
  locally reproduced baselines. Exact ties use the declared order; complexity,
  glossy recall and variability are also visible for review.
- Lock the winning configuration, refit all 451 real development scans, and
  serialize the fitted feature engineering, scaling and trained classifier.
  If SMOTE wins, recompute it from full development data; fold-local synthetic
  data are never combined.
- The project lead reviews and approves the locked model before independent
  evaluation. Do not retrain or change settings once the owner evaluates.

## Reproduction

Use Python as documented in the existing pinned requirements. The original
repository and approved extracted development bundle must be separate folders.
From the repo root:

```sh
export PAPER_DEVELOPMENT_ROOT=/absolute/path/paper-development-2026-12-16
python -m unittest discover -s tests -p test_model_evaluation.py -v
python -m unittest discover -s tests -p test_model_selection.py -v
python -m scripts.model_evaluation tune --development-root "$PAPER_DEVELOPMENT_ROOT"
python -m scripts.model_evaluation refit --development-root "$PAPER_DEVELOPMENT_ROOT"
```

Run the existing preprocessing and augmentation tests **from the extracted
bundle**, not from the full checkout. Do not execute cleaning, split-replay,
or any holdout-dependent tests. The two new notebooks use these same functions.
No existing notebook needs to be rerun.

### Inference

Load only a trusted model artifact with its matching JSON lock and hash:

```python
import pandas as pd
from scripts.model_evaluation import load_locked_model
model, metadata = load_locked_model()
example = pd.DataFrame([{"red_hz": 1000, "green_hz": 1200,
                          "blue_hz": 950, "clear_hz": 3150}])
print(model.predict(example))
```

The example frequencies are illustrative, not observed sensor results.
All channels must be positive and finite.

### Independent evaluation (authorized owner only)

The owner must receive the final model, selected configuration, matching code
and hashes before opening the held-out measurements. Moustafa's actual approval
must explicitly identify the model and selected configuration. The owner creates
an approval JSON outside version control with these keys:

- `approved`: true only after approval.
- `authorized_by`: Moustafa Mohamed.
- `evaluation_owner`: designated evaluation owner's name.
- `approval_reference`: genuine approval reference or record.
- `model_sha256`: exact value from models/jana_selected_pipeline.json.
- `selected_pipeline_sha256`: exact value from the same model metadata.

Then run once:

```sh
python -m scripts.model_evaluation evaluate-owner --owner-root /path/to/owner/checkout --approval-file /path/to/real-approval.json
```

The script fails closed if the approval does not match the artifact, validates
the frozen manifest and test export, and writes a one-shot attempt marker before
opening the held-out sensor data. A failure after that point requires investigation
by the evaluation owner rather than a silent retry. The approval JSON is an
operational guard, not a cryptographic signature: the owner must verify that
approval is authentic. Keep original test readings with the custodian.

## Scientific interpretation

Development metrics are scan-level selection estimates: the same five folds
were used for baseline selection and tuning; 250 legacy readings have unknown
sheet identities and repeated physical positions may cross folds. Report mean
Macro F1 and fold variability, not an unbiased performance estimate. The final
80 real scans from 11 independent sheets support a small pilot, not a broad
generalization claim. Paper color and finish, lighting, sensor distance, limited
sheet coverage and correlated observations may affect performance.

## Draft figure-index addition (separate; shared index unchanged)

Source: notebooks/07_Hyperparameter_Tuning.ipynb. Dataset: frozen December 16
development partition, 451 real scans.

| Caption | PNG/PDF filename stem |
| --- | --- |
| Mean five-fold validation Macro F1 before and after tuning for the six shortlisted configurations. | 07_baseline_vs_tuned |
| Successful hyperparameter trials by candidate; diamond marks the selected trial. | 07_hyperparameter_search |
| Mean Macro F1 per frozen validation fold for each candidate's selected trial. | 07_validation_fold_consistency |
| Pooled real out-of-fold per-class precision, recall and F1 of the selected configuration. | 07_selected_per_class_metrics |

Only after the owner evaluates the locked pipeline, the following additional
figures may be added (source: notebooks/08_Final_Evaluation.ipynb):

| Caption | PNG/PDF filename stem |
| --- | --- |
| Independent-test confusion matrix with real scan counts (80 observations). | 08_independent_confusion_matrix |
| Development fold means versus independent test scores, with different evaluation populations and limitations. | 08_development_vs_independent |

All figures export to 300 DPI PNG and vector PDF. Captions above describe the
intended outputs and should be matched to actual results before paper submission.

## Actual development-validation results — December 17, 2026

All 144 parameter configurations (24 per candidate, including their original
parameters) completed all five frozen folds: 720 successful fold fits, zero
failed fits. All six reproduced baseline Macro F1 scores matched Farida's stored
values exactly in the pinned environment. The new model-evaluation test suite
passed all 16 checks, in addition to 29 preprocessing/augmentation tests and
13 baseline model-selection tests. Both new notebooks executed from fresh
Jupyter kernels without code-cell errors. Python 3.14.8 was used on macOS ARM64
with the repository's exact six dependency pins.

| Rank | Candidate | Original Macro F1 (%) | Best Macro F1 (%) | Δ (percentage points) | Accuracy (%) | SD (percentage points) | Glossy recall (%) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | C03 Random Forest, combined, baseline | 77.47 | 78.42 | +0.96 | 82.52 | 4.47 | 35.64 |
| 2 | C02 Random Forest, combined, class weights | 77.56 | 78.23 | +0.67 | 81.64 | 4.33 | 43.64 |
| 3 | C01 Random Forest, clear-normalized, class weights | 77.76 | 77.76 | 0.00 | 80.12 | 8.83 | 61.45 |
| 4 | C05 Gradient Boosting, combined, class weights | 75.98 | 76.82 | +0.84 | 79.63 | 3.58 | 51.64 |
| 5 | C06 KNN, clear-normalized, SMOTE | 73.96 | 76.73 | +2.77 | 78.79 | 5.08 | 70.91 |
| 6 | C04 Decision Tree, clear-normalized, SMOTE | 76.55 | 76.55 | 0.00 | 78.79 | 7.92 | 65.45 |

C03-T03 is the locked configuration because the prespecified primary metric is
mean Macro F1; it also achieved the highest mean accuracy among tuned candidates.
It uses combined sensor-derived features (clear frequency, red proportion and
green proportion), standard scaling, 200 trees, maximum depth 12, minimum split
size 2, minimum leaf size 1, square-root feature sampling and random seed 42.
No class weighting or augmentation is applied in the full-development refit.
Its mean Macro F1 increased 0.96 percentage points compared with its own
baseline and 0.66 points over the highest original shortlisted score.

C03's lead over C02 is only 0.19 percentage points; the weighted C02 has
slightly lower fold variability and higher glossy recall. KNN produced the
largest improvement and higher glossy recall, while Gradient Boosting had the
smallest fold-to-fold fluctuation. C03's low glossy recall is a substantive
trade-off and its selection does not imply a statistically reliable superiority.
The predefined ranking was retained rather than changing the objective after
observing the validation results.

The selected candidate's pooled out-of-fold class metrics were:

| Class | Precision (%) | Recall (%) | F1 (%) | Real scans |
| --- | ---: | ---: | ---: | ---: |
| Black matte paper | 91.01 | 100.00 | 95.29 | 81 |
| Cardboard | 91.11 | 94.25 | 92.66 | 87 |
| Colored craft paper | 97.27 | 81.68 | 88.80 | 131 |
| Glossy paper | 54.55 | 35.29 | 42.86 | 51 |
| White printing paper | 65.12 | 83.17 | 73.04 | 101 |

Of 51 glossy development scans, 18 were correctly recognized and 33 were
classified as white printing paper. Fold-averaged glossy recall (35.64%) differs
slightly from pooled recall (35.29%) because fold group sizes vary. This is
consistent with possible limitations of RGB/clear measurements in distinguishing
surface finish, but the observations do not establish that cause.

All 451 development scans were used in a fresh final refit. The resulting
joblib pipeline was reloaded and predictions matched its pre-serialization
predictions. The pipeline and selection lock are stored under models/ and
results/hyperparameter_tuning/, respectively.

The publication figures were regenerated from the recorded CSVs using
`python -m scripts.tuning_figures` to improve label placement and comparisons.
`figure_refinement_run.json` records the figure inputs, source and output hashes.
This presentation-only step did not modify candidate scores, selected parameters,
the fitted model, or the original experiment script.

**Independent evaluation is pending.** No independent sensor readings were
accessed or used for tuning, refitting, tests or notebook execution. No
independent-test accuracy or Macro F1 is reported. Approval and custody must be
confirmed before the owner runs the one-time holdout evaluation.
