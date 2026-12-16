# December 16 development and evaluation handoff

The development bundle contains 451 real scans, the frozen split manifest, a loader and the final development EDA. The manifest describes 80 reserved scans on 11 sheets using source keys, paper classes and sheet IDs. It contains no test readings or audit flags.

## Development

Extract the bundle and run `notebooks/03_final_eda.ipynb` from the extracted root or its `notebooks` directory. Use Python 3.11 or later with NumPy, pandas, Matplotlib 3.10 or later and a Jupyter kernel. The default notebook runs using only the files provided in the bundle.

Use the same verified loader from the extracted root for preprocessing and model comparisons.

```python
from scripts.development_data import CHANNELS, load_development

development, manifest = load_development()
X = development[CHANNELS]
y = development["class"]
folds = development["validation_fold"]
```

The loader checks both file hashes, validates the partition and fold rules, and joins development scans to the manifest by `source_file` and one-based `source_row`. For fold `k`, validate on `folds == k` and fit on `folds != k`. Use `sheet_id` for checking groups. The legacy 250 scans have blank sheet IDs and colors. Leave those values unknown. Known sheets stay whole, but the fixed five folds estimate scan-level performance because legacy positions may be correlated across folds.

Use the four frequencies and features derived solely from them. Exclude `class` from predictors and keep timestamps, sheet IDs, colors, filenames, source rows, audit notes, partitions, folds and collection order out of the features. Fit scaling, imputation, feature selection, dimensionality reduction, class weights, SMOTE and any noise parameter estimates inside each training fold. Use real, unmodified validation observations and keep preprocessing steps comparable across the four planned experiments. For Gaussian noise, use fixed-spot training repeats or describe assumed noise levels as exploratory. Derive features again after channel augmentation.

## Evaluation custody

The project lead coordinates custody. Give the development team this bundle. Keep the raw December 16 collection archive, the cleaned test export and the full collection QA audit in the evaluation owner's checkout. The full repository and its history contain these files. A bundle limits what is distributed for development, while existing repository readers retain their current access. Record who held the files and any known access to held-out readings before model selection.

From the full checkout, the evaluation owner can create the bundle with `python -m scripts.development_data --bundle paper-development-2026-12-16.zip`. The command includes only the approved files. It does not need to read the raw archive, cleaned test export or either cleaning audit. Use the verified split for this version throughout.

After selecting the pipeline, refit on all 451 development scans. The evaluation owner verifies the frozen test export, evaluates once on the 80 real held-out scans and records the results before enabling the notebook’s final comparison. Report scan-level metrics and the performance across the 11 test sheets. With two or three test sheets per class, describe results as a pilot under the sampled conditions.
