# Completed independent evaluation

The custodian evaluated locked configuration C03-T03 once at code revision
`4cedecfe66c98464b8c7ed4c6371da11e9135753` on the December 16, 2026 frozen
independent partition. The results cover 80 real scans from 11 physical sheets.

- Model SHA-256 is `29706c210d5269ef7b2f087d48afcb491bd6de28a944864d5bd8babc3651d046`.
- Selection SHA-256 is `44a99666cf849dd0514f9fbdaf5a4b400daad86c235a41e7b3b86a85ec038867`.
- Independent scan accuracy was 78.75% (63/80), macro F1 was 76.42%, and unweighted mean sheet accuracy was 77.86%.

The custodian stores the private approval, attempt marker, and completed run record
under `.paper-evaluation/`. The [paper](../../docs/research/paper.tex) and
[figure index](../../docs/research/figure-index.md#independent-evaluation)
present the verified aggregates. To regenerate the paper figures with the
existing plotting dependencies, pass the directory containing the completed
run and its aggregate CSV and JSON files.

```text
python -m scripts.plot_independent_results <completed-run-directory>
```

This command reads the completed report, class metrics, confusion matrix, and
sheet summary. It does not load sensor readings or score the model.
