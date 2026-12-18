# Paper Classification Based on Color Sensors Only Project

This university machine learning project studies whether readings from a low-cost color sensor can distinguish common paper types. The team built an ESP32-based scanner and collected labeled readings. The cleaned dataset contains 531 scans. Use the 451 development scans for model selection and reserve the remaining 80 for final evaluation.

**Research question:** Is a color sensor enough to classify paper types?

## Completed evaluation and paper

The selected Random Forest, C03-T03, was refitted on 451 development scans. Its mean five-fold development macro F1 was **78.42%**, with **82.52%** mean accuracy. Screening and tuning used the same fixed folds.

The locked model was evaluated once on **80 independent scans from 11 sheets**. It correctly classified 63 scans, with **78.75% accuracy**, **76.42% macro F1**, and **77.86% unweighted mean sheet accuracy**. Glossy recall was 5/14 (35.71%). See the [paper PDF](output/pdf/paper.pdf), [editable source](docs/research/paper.tex), and [figure index](docs/research/figure-index.md).

The color sensor supported a proof of concept under the sampled conditions. Glossy errors show that it was insufficient on its own for dependable unattended sorting across all five classes. The independent cohort was small, scans from the same sheet are correlated, and 250 legacy development scans lack sheet IDs. The paper proposes controlled lighting and geometry, followed by tests of inexpensive directional or infrared reflectance sensors.

## Website

The local website includes Hana's live paper classifier and an interactive research dashboard. It uses the locked C03-T03 Random Forest trained on 451 development scans. The server checks the bundled model's integrity at startup.

![Prediction page](images/website/prediction.png)

![Research dashboard](images/website/dashboard.png)

From the repository root, with Python 3.10 or newer, run:

```sh
python website/server.py
```

Open http://127.0.0.1:8000 in desktop Chrome or Edge. Select **Research dashboard** to explore the findings, or **Try a sample** to classify a recorded development scan. The server requires only Python's standard library.

For live scans, connect the ESP32 with a USB data cable, close Arduino Serial Monitor and any logger, choose **Connect scanner**, and select the device's serial port. Place paper at the sensor and press the physical **SCAN** button. Keep the lighting, distance and position consistent with the collection setup. The board needs the project firmware in [arduino/paper_classifier](arduino/paper_classifier/paper_classifier.ino).

If the port is missing, check the USB data cable and device driver. If the port is busy, close other serial applications. If connection is unavailable, use desktop Chrome or Edge and open the local server address. If the sensor reports an error, check its wiring and illumination.

## Hardware and data collection

A NodeMCU ESP-32S V1.1 reads the frequency output of a GY-31 module with a TCS3200 color sensor. Pressing the scan button triggers the firmware to measure red, green, blue, and clear channels.

- Open [the sketch](arduino/paper_classifier/paper_classifier.ino) in Arduino IDE with ESP32 board support to inspect or reproduce the firmware.
- Install pySerial with `python -m pip install pyserial` and close Arduino Serial Monitor. Run one logger at a time from the repository root. Both use 115200 baud and default to `COM3`. Append `--port COM5` if the board is on COM5.

| Purpose | Command | Local output in [scripts/data_collection/](scripts/data_collection/) |
| --- | --- | --- |
| Additional training scans | `python scripts/data_collection/log_scans.py` | `paper_scans_train.csv` |
| New sheets for the independent split | `python scripts/data_collection/log_test_scans.py` | `paper_scans_test.csv` |

Enter `class, sheet ID, color` on one line. For a new sheet, replace `<unused ID>` in `colored craft paper, <unused ID>, red` with an ID that contains no spaces and has never been used in either dataset. Wait for **Ready**, then press **SCAN** once per spot. Enter another line when the sheet or surface color changes. Keep the same ID for different spots or colors on the same sheet. Press **Ctrl+C** to stop.

The loggers check IDs against both local CSVs and archived training and test CSVs. Keep the local files together. Git ignores both outputs, so coordinate sheet IDs across machines. When archiving another batch, include only newly collected scans and check timestamps against earlier batches. Keep the entire new collection separate until the whole-sheet split is frozen.

![Wiring reference for the NodeMCU ESP-32S and GY-31 sensor](images/hardware/paper-classifier-wiring.png)

The diagram is a hardware reference. Its example labels come from an earlier design stage. The table below lists the classes used in the collected dataset.

## Dataset

Use the [development-only bundle](docs/research/evaluation-handoff.md) for preprocessing, model selection and [03_final_eda.ipynb](notebooks/03_final_eda.ipynb). The [December 16 split](#december-16-split) is fixed. Loading the original training snapshot alongside the development file would count those 312 scans twice.

### December 14 training snapshot

To reproduce the first cleaning step, start with [training_scans.csv](data/data_raw/training_scans.csv). This December 14, 2026 snapshot contains **312 raw scans** across five classes. Load this file alone because it already includes both batches below. The reproducible cleaning workflow is [02_clean.ipynb](notebooks/02_clean.ipynb); its outputs are [training_scans_clean.csv](data/data_clean/training_scans_clean.csv) and [cleaning_audit_log.json](data/audit/cleaning_audit_log.json). The notebook retains every scan, preserves unknown metadata as blank, validates finite positive sensors and timestamp offsets before ratio checks, records source-row review notes, and checks that the raw file remains unchanged. The first section always cleans this snapshot independently. The final section runs only after a completed collection has been archived. Neither section fits preprocessing.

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

Run all cells of [02_clean.ipynb](notebooks/02_clean.ipynb) from the repository root or the notebooks directory with NumPy and pandas 2.0 or later. The notebook verifies every training record against the original CSV or the December 14 archive. It compares all four frequencies as exact decimals and reports the source rows if any value differs or loses precision during cleaning.

The audit records SHA-256 hashes for the merged snapshot, both constituent files and the clean CSV. It omits the run time so identical inputs reproduce identical files. Each transformation reports how many rows it processed and which rows gained a field or changed a value. All 312 rows receive an audit note. The separate flagged row list identifies the scans requiring review. Keep the note out of model inputs because the outlier check uses class labels.

Run `python -m unittest discover -s tests -v` from the repository root with Python 3.11 or later. The tests run the notebook cells against temporary copies.

### December 16 split

The December 16 archive contains **219 scans from 28 new sheets**. Cleaning retained every scan. The evaluation owner keeps the raw archive and full collection QA audit. Development EDA computes descriptive sensor checks on development readings only.

The 15% target for 531 scans is 79.65 scans. The nearest feasible whole-sheet allocation reserved **80 scans from 11 sheets (15.07%)** for testing. The other 139 new scans from 17 sheets joined the original 312, giving **451 development scans (84.93%)**. The `TEST-` prefix identifies collection origin. Always use the manifest to determine partition membership.

| Paper type | New scans | Development scans | Test scans | Known development sheets | Test sheets |
| --- | ---: | ---: | ---: | ---: | ---: |
| Black matte paper | 44 | 81 | 12 | 5 | 2 |
| Cardboard | 25 | 87 | 17 | 2 | 2 |
| Colored craft paper | 47 | 131 | 21 | 10 | 3 |
| Glossy paper | 33 | 51 | 14 | 2 | 2 |
| White printing paper | 70 | 101 | 16 | 6 | 2 |
| **Total** | **219** | **451** | **80** | **25** | **11** |

Only new sheets were eligible for testing. The split reserved at least two per class, minimized deviation from the overall target, then minimized squared deviations from 15% of each class. Seed 42 resolved equivalent sheet choices. Assignments used class, sheet ID, source and scan counts only. All five validation folds contain all five classes. Folds 1 through 5 contain 94, 90, 89, 89 and 89 scans, respectively.

#### Reproduce the partition and share the development bundle

Use Python 3.11 or later with NumPy, pandas 2.0 or later, Matplotlib 3.10 or later and a Jupyter kernel. Run commands from the repository root.

1. From the evaluation owner's full checkout, run [02_clean.ipynb](notebooks/02_clean.ipynb) to reproduce the cleaned snapshot and both partitions. With the cleaned snapshot in place, `python -m scripts.prepare_split` reproduces the split alone. Use `--archive` only to restore the December 16 archive from an identical local log. Replay verifies the frozen collection and the regenerated development CSV, test CSV, and manifest against their release hashes before writing split outputs. Archive new collections under a separate dataset version.
2. Run `python -m scripts.development_data --bundle paper-development-2026-12-16.zip` to package the verified development data, sensor-free manifest, development notebooks, preprocessing and augmentation modules, tests and requirements. Share that bundle with the modeling team. The holdout files and full collection audit stay with the evaluation owner.
3. Run [03_final_eda.ipynb](notebooks/03_final_eda.ipynb), [04_Preprocessing.ipynb](notebooks/04_Preprocessing.ipynb), and [05_Data_Augmentation.ipynb](notebooks/05_Data_Augmentation.ipynb) from the extracted bundle. Follow the [evaluation handoff](docs/research/evaluation-handoff.md) to install the pinned environment and run the bundle tests.
4. In the full checkout, install the same augmentation requirements with `python -m pip install -r requirements-augmentation.txt` before running `python -m unittest discover -s tests -v`. The frozen split replay tests require the evaluation owner's files.

| Output | Use |
| --- | --- |
| `data/data_clean/development_scans_clean.csv` | Training snapshot plus surplus whole sheets. Use this alone for model development. |
| `data/data_clean/test_scans_clean.csv` | Reserved sheets for the one final evaluation. |
| `data/audit/split_manifest.csv` | Join by `source_file` and `source_row`. Each development row has one validation fold from 1 to 5. Test folds are blank. |
| `data/audit/test_cleaning_audit_log.json` | Evaluation owner's collection QA record with input hashes, normalization, reviewed rows, counts and rules. |

For each validation fold, train on the other four development folds. The folds balance class counts while keeping each known sheet together. The 250 unknown IDs receive scan-level assignments, so repeated positions may cross folds and inflate validation estimates. Only the reserved sheets support claims about unseen sheets. Use the four channels and their derivatives as predictors. Exclude the manifest, audit fields, sheet IDs, colors and timestamps. Fit all learned preprocessing and augmentation within training folds.

## Notebook figures

The figures below show the historical training snapshot and selected development analyses. The [research figure index](docs/research/figure-index.md) lists all nine figures, their notebooks, datasets and PDF versions. Run the notebooks to regenerate the PNG and PDF files in [`images/figures/`](images/figures/).

**Raw sensor readings by class**, 312-scan December 14 training snapshot. [All figures from the initial EDA](docs/research/figure-index.md#initial-eda).

![Raw sensor distributions by paper class](images/figures/01_raw_sensor_distributions.png)

**Development scans with recorded and unknown sheet IDs**, 451-scan development set. [All figures from the final EDA](docs/research/figure-index.md#final-eda).

![Development scans by class and sheet ID coverage](images/figures/03_development_sheet_coverage.png)

**Feature scaling comparison**, fold 1 training data using the combined feature set. [Preprocessing figure](docs/research/figure-index.md#preprocessing).

![Fold 1 training feature scaling comparison](images/figures/04_fold_1_scaling_comparison.png)

**Real and synthetic training samples**, fold 1 imbalance-strategy examples. [All augmentation figures](docs/research/figure-index.md#augmentation).

![Fold 1 real and synthetic training samples](images/figures/05_fold_1_real_synthetic_counts.png)

## Repository layout

| Directory | Purpose |
| --- | --- |
| [Hardware and data collection](#hardware-and-data-collection) | Wiring, firmware and collection instructions |
| [`docs/research/`](docs/research/) | IEEE-format research paper and supporting notes |
| [`images/hardware/`](images/hardware/) and [`images/figures/`](images/figures/) | Wiring reference and notebook figures |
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

## Project status

Model selection, tuning, full-development refit, and the one-time independent evaluation are complete. The [evaluation summary](results/evaluation/README.md) links the aggregate figures and the paper. The paper records the study limitations and follow-up recommendations. Confirm course submission requirements and hardware conditions before submitting.

## Contributing

Read the [team and agent guide](AGENTS.md) before starting. Coordinate with the assigned teammates, open a task branch and pull request, and obtain Moustafa Mohamed's review before merging into `main`.
