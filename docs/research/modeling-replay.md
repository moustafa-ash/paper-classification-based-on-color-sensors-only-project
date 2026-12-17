# Development model replay

The review replay used the December 16 development bundle, Git revision
`2533ef1d7fc43c7c9ef19cbf81dd5e6872f7232b`, and Windows 11 AMD64 with Python
3.14.4. It used NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2, scikit-learn
1.10.0, imbalanced-learn 0.14.2, ipykernel 7.4.0, joblib 1.6.0, SciPy 1.18.1 and
threadpoolctl 3.7.0. The reference screening records Python 3.14.4. The
reference tuning records macOS ARM64 and Python 3.14.8. The reference records
do not identify the SciPy and numerical library builds.

| Comparison | Matches |
| --- | ---: |
| Screening configuration summaries | 150 / 156 |
| Screening fold metrics | 763 / 780 |
| Tuning fold confusion matrices | 689 / 720 |
| Shortlisted trial-zero scores | 6 / 6 |

Discrepancies occurred in screening runs for KNN with intensity alone and
Gradient Boosting with raw features. Tuning differences appeared in some
Random Forest and Gradient Boosting trials. For Gradient Boosting, the
reference best trial was C05-T18 at 76.82% macro F1. The Windows best trial
was C05-T02 at 76.54%. Repeating affected examples with default thread settings
produced the same Windows results. The cause remains unconfirmed.

Both runs selected C03-T03 at 78.42% mean development macro F1 and 82.52%
mean development accuracy. The refit used all 451 development scans. Its
compressed bytes differed on Windows, but the decompressed serialization
matched the submitted artifact exactly. The committed outputs remain the
reference results. Report the platform sensitivity when discussing the ranking.
No independent readings were used.
