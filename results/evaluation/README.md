# Independent evaluation — pending owner authorization

The trained pipeline is locked at `models/jana_selected_pipeline.joblib`.
The configuration and SHA-256 lock are in `results/hyperparameter_tuning/selected_pipeline.json`
and `models/jana_selected_pipeline.json`.

The independent partition of 80 real scans on 11 physical sheets has not been
opened or scored by this modeling contribution. No independent results exist
yet. Follow `docs/research/jana-tuning-and-evaluation.md` for the authorized
owner-only command and matching approval record. Do not fabricate metrics or
retrain the selected model using independent test readings.

The designated custodian keeps the attempt record and outputs under
`.paper-evaluation/<manifest-sha256>/` in the custodian directory.
