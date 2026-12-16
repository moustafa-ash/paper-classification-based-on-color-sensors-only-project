# Paper Classification Based on Color Sensors Only Project

This university machine learning project studies whether readings from a low-cost color sensor can distinguish common paper types. The team built an ESP32-based scanner and collected labeled readings. The next phase covers exploratory data analysis (EDA), preprocessing, model evaluation, and an IEEE-format research report.

**Research question:** Is a color sensor enough to classify paper types?

## Hardware and data collection

A NodeMCU ESP-32S V1.1 reads the frequency output of a GY-31 module with a TCS3200 color sensor. Pressing the scan button triggers the firmware to measure red, green, blue, and clear channels.

- Open [the sketch](arduino/paper_classifier/paper_classifier.ino) in Arduino IDE with ESP32 board support to inspect or reproduce the firmware.
- Install pySerial with `python -m pip install pyserial` and close Arduino Serial Monitor. Run one logger at a time from the repository root. Both use 115200 baud and default to `COM3`. Append `--port COM5` if the board is on COM5.

| Purpose | Command | Local output in [scripts/data_collection/](scripts/data_collection/) |
| --- | --- | --- |
| Additional training scans | `python scripts/data_collection/log_scans.py` | `paper_scans_train.csv` |
| Final test scans on newly purchased, reserved sheets | `python scripts/data_collection/log_test_scans.py` | `paper_scans_test.csv` |

Enter `class, sheet ID, color` on one line, for example `colored craft paper, C08, red` for training or `colored craft paper, TEST-C01, red` for a different test sheet. Use a unique ID per physical sheet across both datasets. Wait for **Ready**, then press **SCAN** once per spot. Enter another line when the sheet or surface color changes. Keep the same ID for different spots or colors on the same sheet. Press **Ctrl+C** to stop.

The loggers check IDs against both local CSVs and archived training and test CSVs. Keep the local files together. Git ignores both outputs, so coordinate sheet IDs across machines. When archiving another batch, include only newly collected scans and check timestamps against earlier batches. Keep the entire new collection separate until the whole-sheet split is frozen.

![Wiring reference for the NodeMCU ESP-32S and GY-31 sensor](images/hardware/paper-classifier-wiring.png)

The diagram is a hardware reference. Its example labels come from an earlier design stage. The table below lists the classes used in the collected dataset.

## Dataset

Start EDA and cleaning with [training_scans.csv](data/data_raw/training_scans.csv). This December 14, 2026 snapshot contains **312 raw scans** across five classes. Load this file alone because it already includes both batches below. The reproducible cleaning workflow is [02_clean.ipynb](notebooks/02_clean.ipynb); its outputs are [training_scans_clean.csv](data/data_clean/training_scans_clean.csv) and [cleaning_audit_log.json](data/audit/cleaning_audit_log.json). The notebook retains every scan, preserves unknown metadata as blank, validates finite positive sensors and timestamp offsets before ratio checks, records source-row review notes, and checks that the raw file remains unchanged. The first section always cleans this snapshot independently. The final section runs only after a completed collection has been archived. Neither section fits preprocessing.

The [original CSV](data/data_raw/paper_scans.csv) contains **250 labeled scans** across five classes. The team scanned different spots on approximately 23–25 physical sheets, including 8–10 black matte sheets, 3 large cardboard pieces, and 4 sheets each of white printing, glossy, and light-blue craft paper. The cardboard included brown, white-coated, and black-painted surfaces. Individual sheet IDs and per-scan surface colors were not recorded. Use timestamps to investigate duplicate records. CSV order cannot establish sheet identity.

The [December 14 batch](data/data_raw/paper_scans_train_2026-12-14.csv) contains **62 scans from eight identified sheets**. Sheets `C01` through `C07` were yellow, orange, red, green, blue, brown and black craft paper, respectively. Sheet `CB01` was brown cardboard. The [correction log](data/audit/paper_scans_train_corrections.csv) records the spelling correction from `brwon` to `brown` for batch rows 54–62 before archiving. The archived batch matches the log's `sha256_after`.

| Paper type | Original | December 14 | Training total |
| --- | ---: | ---: | ---: |
| Black matte paper | 49 | 0 | 49 |
| Cardboard | 70 | 9 | 79 |
| Colored craft paper | 52 | 53 | 105 |
| Glossy paper | 32 | 0 | 32 |
| White printing paper | 47 | 0 | 47 |
| **Total** | **250** | **62** | **312** |

To reproduce the training table, align the columns by name and append the December 14 batch to the original in file order. Leave the two new metadata fields blank for the original scans. Counting data rows from 1 and excluding headers, rows 1–250 map directly to the original CSV and rows 251–312 map to batch rows 1–62. All measured readings are preserved.

| Column | Meaning |
| --- | --- |
| `timestamp` | Scan start time recorded by the logger, with UTC offset |
| `class` | Operator-entered paper type and the prediction target |
| `red_hz` | Measured sensor output frequency through the red filter, in hertz |
| `green_hz` | Measured sensor output frequency through the green filter, in hertz |
| `blue_hz` | Measured sensor output frequency through the blue filter, in hertz |
| `clear_hz` | Measured sensor output frequency through the clear channel, in hertz |
| `sheet_id` | Physical sheet identifier for grouping scans in validation, blank when unknown |
| `color` | Observed color for coverage and error analysis, blank when unknown |

Use the four sensor readings and their derivatives as predictors. See the [class imbalance experiment plan](AGENTS.md#compare-class-imbalance-strategies) for the baseline, class weighting, SMOTE and Gaussian noise comparisons.

### Reproduce the cleaned snapshot

Run all cells of [02_clean.ipynb](notebooks/02_clean.ipynb) from the repository root or the notebooks directory with NumPy and pandas 2.0 or later. The notebook reads the December 14 archive only to verify the timestamp, class, sheet ID and color of each corresponding training record. A mismatch stops the export and reports the affected training rows.

The audit records SHA-256 hashes for both inputs and the clean CSV. It omits the run time so identical inputs reproduce identical files. Each transformation reports how many rows it processed and which rows gained a field or changed a value. All 312 rows receive an audit note. The separate flagged row list identifies the scans requiring review. Keep the note out of model inputs because the outlier check uses class labels.

Run `python -m unittest discover -s tests -v` from the repository root with Python 3.11 or later. The tests run the notebook cells against temporary copies.

### Prepare the independent test sheets

**Current status** — The original training snapshot has 312 scans before and after cleaning. The new collection and final split are pending. No test results are reported.

Use Python 3.11 or later with NumPy, pandas 2.0 or later, Matplotlib 3.10 or later and a Jupyter kernel. Run commands from the repository root.

1. Complete the test log on newly purchased sheets and stop the logger. Confirm each physical sheet has one globally unique ID across collectors. Use the same ID for different colors on a sheet.
2. Run `python -m scripts.prepare_split --archive` **once after collection**. This takes the logger lock, validates the completed file and preserves its exact bytes in `data/data_raw/paper_scans_test.csv`. It refuses to replace a different archive. Never append the original training batches to the 312 rows again.
3. To reproduce the exports from the archive, run [02_clean.ipynb](notebooks/02_clean.ipynb) or `python -m scripts.prepare_split` with the cleaned training snapshot present. The workflow stops for missing fields, invalid labels, conflicting or reused sheet IDs, timestamps without offsets, invalid frequencies and repeated UTC instants with identical measurements. Review flags preserve intentional spot repeats and unusual ratios.
4. Run [03_final_eda.ipynb](notebooks/03_final_eda.ipynb) with its default settings. It displays development readings and partition counts. Only after recording the final evaluation, set `FINAL_EVALUATION_COMPLETE = True` and rerun to compare both partitions. Keep the saved default disabled during model selection.

#### Why the split may differ from 85/15

All 312 original scans stay in development. Only new sheets are eligible for test. The split reserves at least two sheets of each class where available, or the only sheet if there is just one. Check the reported classes with fewer than two sheets before claiming coverage. The algorithm chooses the closest feasible total to 15% of all scans, then minimizes squared deviations from 15% of each class. Seed 42 resolves equivalent sheet choices. Assignments use only class, sheet ID, source and scan counts. Freeze them before fitting models.

| Output | Use |
| --- | --- |
| `data/data_clean/development_scans_clean.csv` | Training snapshot plus surplus whole sheets. Use this alone for model development. |
| `data/data_clean/test_scans_clean.csv` | Reserved sheets for the one final evaluation. |
| `data/audit/split_manifest.csv` | Join by `source_file` and `source_row`. Each development row has one validation fold from 1 to 5. Test folds are blank. |
| `data/audit/test_cleaning_audit_log.json` | New batch counts, input hashes, normalization and review rows, achieved fractions, sheet coverage and split rules. |

For each validation fold, train on the other four development folds. The folds balance class counts while keeping each known sheet together. The 250 unknown IDs receive scan-level assignments, so repeated positions may cross folds and inflate validation estimates. Only the reserved sheets support claims about unseen sheets. Use the four channels and their derivatives as predictors. Exclude the manifest, audit fields, sheet IDs, colors and timestamps. Fit all learned preprocessing and augmentation within training folds.

## Repository layout

| Directory | Purpose |
| --- | --- |
| [`docs/hardware/`](docs/hardware/) | Build and collection documentation |
| [`docs/research/`](docs/research/) | IEEE-format research paper and supporting notes |
| [`images/hardware/`](images/hardware/) and [`images/figures/`](images/figures/) | Wiring reference and future research figures |
| [`scripts/`](scripts/) and [`arduino/`](arduino/) | Collection logger and ESP32 firmware |
| [`notebooks/`](notebooks/) | Exploratory analysis and experiment notebooks |
| [`data/data_raw/`](data/data_raw/), [`data/data_clean/`](data/data_clean/), and [`data/data_preprocessed/`](data/data_preprocessed/) | Original scans, cleaned data, and derived data |
| [`data/audit/`](data/audit/) | Row-level corrections and other audit records |
| [`models/`](models/) and [`results/`](results/) | Future model artifacts and evaluation results |

## Team

| Member | Responsibilities |
| --- | --- |
| **Moustafa Mohamed** | Team leader, supervisor, and contributor across all stages |
| Omar Nassret | Hardware and data collection |
| Omar Osama | Hardware, data collection, EDA, cleaning, and preprocessing |
| Nour Elhawary | Hardware and data collection |
| Taha Mohamed | Hardware and data collection |
| Ibrahim Hossam | Hardware, data collection, EDA, cleaning, and preprocessing |
| Bouthina Mohamed | EDA, cleaning, and preprocessing |
| Hana Ahmed | EDA, cleaning, and preprocessing |
| Farida Mohamed | Model selection, training, pipeline development, testing, and iteration |
| Jana Bassem | Model selection, training, pipeline development, testing, and iteration |

## Next milestones

1. Audit the scans and collection records, check whether sheet identities can be recovered, and document cleaning decisions.
2. Define evaluation splits, establish a baseline, and compare models using only the sensor readings and features derived from them.
3. Evaluate the selected model on held-out data. Report macro F1, accuracy, per-class metrics, and where the model confuses paper types. Qualify conclusions according to the evaluation design.
4. Write the course paper in [`docs/research/`](docs/research/) using the [IEEE conference template](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/). Include an abstract, index terms, introduction, related work, methods, results, discussion, conclusion, and numbered references. Follow the template's figure and table conventions.

## Contributing

Read the [team and agent guide](AGENTS.md) before starting. Coordinate with the assigned teammates, open a task branch and pull request, and obtain Moustafa Mohamed's review before merging into `main`.
