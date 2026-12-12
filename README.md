# Paper Classification Based on Color Sensors Only Project

This university machine learning project studies whether readings from a low-cost color sensor can distinguish common paper types. The team built an ESP32-based scanner and collected labeled readings. The next phase covers exploratory data analysis (EDA), preprocessing, model evaluation, and an IEEE-format research report.

**Research question:** Is a color sensor enough to classify paper types?

## Hardware and data collection

A NodeMCU ESP-32S V1.1 reads the frequency output of a GY-31 module with a TCS3200 color sensor. Pressing the scan button triggers the firmware to measure red, green, blue, and clear channels. The Python logger records the scan timestamp, the class entered by the operator, and the four readings.

- Open [the sketch](arduino/paper_classifier/paper_classifier.ino) in Arduino IDE with ESP32 board support to inspect or reproduce the firmware.
- [The logger](scripts/data_collection/log_scans.py) uses Python 3 and `pySerial`. It connects at 115200 baud. `COM3` is the default, and `--port` selects the board's actual port. Close Arduino Serial Monitor before opening the logger.
- The logger appends to a separate `paper_scans.csv` beside the script. That output is ignored by Git. The archived course dataset is under [`data/data_raw/`](data/data_raw/).

![Wiring reference for the NodeMCU ESP-32S and GY-31 sensor](images/hardware/paper-classifier-wiring.png)

The diagram is a hardware reference. Its example labels come from an earlier design stage. The table below lists the classes used in the collected dataset.

## Dataset

The [original CSV](data/data_raw/paper_scans.csv) contains **250 labeled scans** across five classes. Each row represents one scan. The number of distinct physical sheets and the grouping of scans by sheet are unknown.

| Paper type | Scans |
| --- | ---: |
| Black matte paper | 49 |
| Cardboard | 70 |
| Colored craft paper | 52 |
| Glossy paper | 32 |
| White printing paper | 47 |
| **Total** | **250** |

| Column | Meaning |
| --- | --- |
| `timestamp` | Scan start time recorded by the logger, with UTC offset |
| `class` | Operator-entered paper type and the prediction target |
| `red_hz` | Measured sensor output frequency through the red filter, in hertz |
| `green_hz` | Measured sensor output frequency through the green filter, in hertz |
| `blue_hz` | Measured sensor output frequency through the blue filter, in hertz |
| `clear_hz` | Measured sensor output frequency through the clear channel, in hertz |

## Repository layout

| Directory | Purpose |
| --- | --- |
| [`docs/hardware/`](docs/hardware/) | Build and collection documentation |
| [`docs/research/`](docs/research/) | IEEE-format research paper and supporting notes |
| [`images/hardware/`](images/hardware/) and [`images/figures/`](images/figures/) | Wiring reference and future research figures |
| [`scripts/`](scripts/) and [`arduino/`](arduino/) | Collection logger and ESP32 firmware |
| [`notebooks/`](notebooks/) | Exploratory analysis and experiment notebooks |
| [`data/data_raw/`](data/data_raw/), [`data/data_clean/`](data/data_clean/), and [`data/data_preprocessed/`](data/data_preprocessed/) | Original scans, cleaned data, and derived data |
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
