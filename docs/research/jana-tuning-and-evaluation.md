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

Install the [pinned dependencies](../../requirements-augmentation.txt). Run these
commands from the repository root. The approved development bundle must be in a
separate folder.

- Verify the committed model, selection, inference source and dependencies
  without deserializing with `python -m scripts.model_evaluation verify-lock`.
- Set `PAPER_DEVELOPMENT_ROOT` to the extracted bundle. Run the model selection
  and evaluation tests using `python -m unittest discover -s tests -p "test_model_*.py" -v`.
  Run the preprocessing and augmentation tests from the bundle.
- For a fresh replay, use a new output directory outside the checkout. Supply
  the same directory to both commands below. The replay keeps the committed
  selection, model and figures intact.

```text
python -m scripts.model_evaluation tune --development-root <bundle> --output-root <replay>
python -m scripts.model_evaluation refit --development-root <bundle> --output-root <replay>
```

Notebook 06 writes screening artifacts, so use a disposable checkout for it.
Notebook 07 displays committed results when present. See the
[Windows replay report](modeling-replay.md) for agreement and differences.
Skip cleaning, split replay and any holdout-dependent tests during development.

### Independent evaluation (authorized owner only)

The project lead confirms the history of access to the held-out readings and
designates a single custodian directory. Retain that directory and its attempt
record across code checkouts. Use the model and selection from the reviewed release.

The custodian verifies the actual approval from Moustafa Mohamed and creates an
external JSON record with these fields.

- `approved` is the JSON boolean `true`.
- `authorized_by` is `Moustafa Mohamed`.
- `evaluation_owner` names the designated custodian.
- `approval_reference` identifies the genuine approval record.
- `code_commit` is the full reviewed revision used for evaluation.
- `model_sha256` and `selected_pipeline_sha256` are the approved artifact hashes.

The JSON records authorization. The custodian verifies its authenticity outside
the script. From the approved checkout, run once with the same custodian directory.

```text
python -m scripts.model_evaluation evaluate-owner --owner-root <custodian-directory> --approval-file <external-approval.json>
```

The command validates approval, release bytes, inference source and dependencies
before loading the model. It verifies the manifest before reserving the attempt
under `.paper-evaluation/<manifest-sha256>/` in the custodian directory. An
interrupted attempt keeps its marker. The custodian investigates any failure.
Keep the original approval and readings private. Share aggregate results only
after the custodian checks them. Set `PAPER_EVALUATION_OWNER_ROOT` to the custodian
directory when using notebook 08 to display status and results.

## Scientific interpretation

Development metrics are scan-level selection estimates: the same five folds
were used for baseline selection and tuning; 250 legacy readings have unknown
sheet identities and repeated physical positions may cross folds. Report mean
Macro F1 and fold variability, not an unbiased performance estimate. The final
80 real scans from 11 independent sheets support a small pilot, not a broad
generalization claim. Paper color and finish, lighting, sensor distance, limited
sheet coverage and correlated observations may affect performance.

See the [shared figure index](figure-index.md) for the tuning figures. The custodian generates the notebook 08 figures during the authorized evaluation.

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
