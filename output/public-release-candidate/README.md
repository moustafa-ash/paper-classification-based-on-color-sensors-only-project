# Paper classification using a color sensor

Can a low-cost color sensor distinguish five paper types? We used a NodeMCU ESP-32S and a GY-31 / TCS3200 sensor to measure red, green, blue and clear-channel frequencies. The classes were black matte paper, cardboard, colored craft paper, glossy paper and white printing paper.

[Read the IEEE paper](paper/paper.pdf) | [Editable LaTeX source](paper/paper.tex)

## Results

The selected random forest, C03-T03, used clear frequency and two relative color features. It was refitted on 451 development scans. The mean over five development folds was 78.42% macro F1 and 82.52% accuracy. Screening and tuning reused these folds.

The locked model was evaluated once on 80 scans from 11 held-out sheets. It correctly classified 63 scans, with 78.75% accuracy, 76.42% macro F1 and 77.86% unweighted mean sheet accuracy. Glossy recall was 5/14 (35.71%). Nine glossy scans were classified as white printing paper.

| Independent results | Files |
| --- | --- |
| Confusion matrix | [PNG](images/figures/08_independent_confusion_matrix.png) · [PDF](images/figures/08_independent_confusion_matrix.pdf) |
| Per-class performance | [PNG](images/figures/08_independent_per_class.png) · [PDF](images/figures/08_independent_per_class.pdf) |
| Per-sheet accuracy | [PNG](images/figures/08_independent_per_sheet.png) · [PDF](images/figures/08_independent_per_sheet.pdf) |
| Development versus independent | [PNG](images/figures/08_development_vs_independent.png) · [PDF](images/figures/08_development_vs_independent.pdf) |
| Aggregate tables | [Metrics](results/metrics.json) · [Classes](results/final_classification_report.csv) · [Confusion matrix](results/final_confusion_matrix.csv) · [Sheets](results/sheet_level_results.csv) |

The sensor was sufficient for a proof of concept under the sampled conditions. The errors, particularly on glossy paper, make it insufficient on its own for dependable unattended sorting across all five classes. The test cohort is small, scans on the same sheet are correlated, and 250 legacy development scans lack sheet IDs. These constraints limit claims about new sheets and conditions.

The paper proposes a controlled lighting and distance fixture, followed by experiments with a low-cost angled photodiode for directional reflectance or an infrared reflectance sensor. These additions have not been tested.

## Reproduction and scope

This candidate contains the paper, figures and aggregate results. The model, experiment code and individual readings remain in the private project repository. The evaluation ran at code revision 4cedecfe66c98464b8c7ed4c6371da11e9135753, with model SHA-256 29706c210d5269ef7b2f087d48afcb491bd6de28a944864d5bd8babc3651d046 and selection SHA-256 44a99666cf849dd0514f9fbdaf5a4b400daad86c235a41e7b3b86a85ec038867.

To compile the LaTeX source, install an IEEEtran-compatible LaTeX distribution and run tectonic paper.tex from the paper directory. The four vector figures are included.
