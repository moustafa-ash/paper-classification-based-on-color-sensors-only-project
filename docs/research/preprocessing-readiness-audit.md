# Preprocessing readiness audit

## Initial read-only audit

Baseline `d16369d` on December 16, 2026, including the pre-existing working-tree changes to both loggers and the split script. Comparing parsed Python with the committed versions showed formatting changes and standard-library import ordering. The intended load is one operator per checkout, with a shared logger lock, and a 531-scan university research dataset.

Applied Ponytail Full, Audit, Debt and Review. Independent standards and requirements reviews covered the firmware and serial protocol, the scripts and their callers, all three notebooks, both collection batches plus the historical snapshot, the cleaning records, split, loader, bundle, tests, Git attributes and documentation. No marked shortcuts were found. The read-only pass used disposable copies and concluded before repairs began.

### Findings register

| ID | Severity and location at baseline | Reproduction, cause and impact | Smallest correction and closure check |
| --- | --- | --- | --- |
| F01 | P1 · `scripts/prepare_split.py:221–275` | In a copy, change a training CSV audit note and recompute its SHA-256 in the cleaning JSON. Replay reports 451 rows but overwrites the development CSV with bytes the verified loader rejects. The publisher checks the mutable input pair and skips output verification. | Serialize the three release outputs and check them against the loader's existing pins before writing. Confirm the modified input cannot change any output or restore an archive. Replay the real release and compare bytes. |
| F02 | P2 · `scripts/data_collection/log_scans.py:64–97,140–153` | A local peer log with a complete-looking row and a missing final newline contributes to the sheet inventory, even though appending to that file is refused. A truncated color or ID can be treated as complete while the other logger proceeds. | Apply the existing newline guard to both local files before loading their sheet IDs. Check that either incomplete file blocks collection and that valid local and archived records retain their labels. |
| F03 | P2 · `scripts/data_collection/log_scans.py:196–244` | Replay `SCAN_BEGIN`, a malformed terminal line such as `SC_N,40,0,60,170`, then a valid `SCAN` without a new begin. One row is saved against the stale timestamp and label. Unrecognized records leave the in-flight scan active. | End the current scan on unrecognized records. Replay damaged, interrupted and fragmented frames, confirming a valid new begin recovers collection. |
| F04 | P2 · `notebooks/01_initial_eda.ipynb`, cell `371aff58` | Set a red reading to negative in a temporary snapshot. The EDA continues and uses it in the ratio check. The positivity gate checks clear alone, although every channel measures frequency. | Require finite positive readings across all four channels. Verify a negative red, green or blue reading fails before diagnostic analysis and the frozen snapshot runs. |
| F05 | P3 · `scripts/development_data.py:120–123` | Add an inline comment to the false switch and bundling refuses a safe notebook. Keep the false assignment and add a second true assignment in the same cell and bundling accepts it. The string check ignores Python assignment semantics. | Check for one explicit false assignment in the input cell. Verify safe formatting works, conflicting or true assignments fail, and the extracted default still executes. |
| F06 | P3 · `notebooks/01_initial_eda.ipynb`, cells `f5975d8c` and `151ca95c` | The first cell prints a contributor-specific absolute path and its committed output publishes that path. The later cell builds a class-count series with no readers. | Print a repository-relative path, refresh the cached path line and remove the unused assignment. Run the notebook and confirm its displayed statistics. |
| F07 | P3 · `arduino/paper_classifier/paper_classifier.ino:10`, `README.md:110`, cleaning notebook introduction | The sketch instructs operators to enter only a class. Both logger commands require class, sheet ID and color. README points to an empty hardware docs directory and the cleaning notebook's introduction omits its working notebook-directory entry point. | Align the text with the verified commands and point readers to the existing hardware guide. Check local links and commands. |
| F08 | P3 · `tests/test_prepare_split.py:124–161` | The synthetic archive/replay test bypasses the frozen batch pin and duplicates end-to-end assertions in the December-specific tests. It tests a workflow the production CLI intentionally rejects. | Keep synthetic algorithm coverage at the pure function boundary. Use the real archive bytes for successful restore and retain the changed-archive rejection and full frozen output checks. |
| F09 | P2 · `tests/test_development_data.py:29–47` | Package a copy with a loader that raises on import. The current notebook test still passes because it uses the checkout module cached in `sys.modules`. A detached invocation fails. | Execute the notebook test in a fresh process rooted at the extracted bundle. Confirm an invalid packaged loader fails and the real bundle works. |

### Baseline evidence

- All 24 unit tests passed on Windows with Python 3.14.4, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2, ipykernel 7.4.0 and nbclient 0.11.0. Both documented logger help commands worked. A second process could not acquire the same logger lock and the lock was released when the first exited.
- Fresh kernels ran all three notebooks and the extracted development notebook from both supported working directory styles. The read-only copy produced the expected notebook outputs and regenerated byte-identical data. The initial kernel harness completed the notebooks but returned a shutdown error, so the final verification uses explicit kernel cleanup.
- An independent CSV and Decimal comparison matched every source field, all four positive frequencies and all 531 unique source keys. The merged 312 are exactly the original 250 plus 62. The 219 new scans join the split exactly once. Assembly, correction audit and UTC duplicate checks passed. The frozen 80-scan test set attains the documented split objective, with class counts 12, 17, 21, 14 and 16. It has 11 known sheets. The 451 development scans have 25 known sheets, and the folds contain 94, 90, 89, 89 and 89 scans. All known sheets stay in one partition and one fold where applicable.
- Independently reproduced the development medians, correlation and QA flags reported in the final EDA. Found no exact normalized timestamp or class-plus-four-channel signature shared across partitions. The new development rows carry only row-level ratio flags. Development EDA recomputes its statistics from development readings. The five-file bundle contains a sensor-free manifest, and the final comparison is off by default.
- Reviewed the documented measurement order, pin mapping, timing and frequency equation against the wiring diagram and [TCS3200 datasheet](https://look.ams-osram.com/m/664723bdb31f55db/original/TCS3200-DS000107.pdf). Reviewed grouping, learned transformations and augmentation against [scikit-learn grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data), [scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) and [imbalanced-learn leakage guidance](https://imbalanced-learn.org/stable/common_pitfalls.html#data-leakage).
- The whole-sheet optimizer has a concrete role and independently reproduces the intended objective. The two logger entry points already share one implementation. Historical EDA, cleaning QA and development EDA have different cohort boundaries and purposes. These checks found no evidenced reason for a new framework or a cross-notebook abstraction.

| Raw input | Baseline SHA-256 |
| --- | --- |
| `paper_scans.csv` | `a2697efb81b795a1cb6aafd26828865c6718f1abbb16976ae10ff0ea9ea721f0` |
| `paper_scans_train_2026-12-14.csv` | `cf47e5cdb6b02371c56e5b6ccf84090e57c882a823bbf344ebc1d6e35b1f41ca` |
| `training_scans.csv` | `7e3abfc7691ca9676952c96ac507b4f63003592df10156264edec8e3a6fb7d13` |
| `paper_scans_test.csv` | `177e4ecd803822c4c7a7630998ef8019825436297aacdd12e4ea5842634d8e9d` |

Baseline size was 734 Python script lines and 652 notebook code lines. The scripts had 105 syntax-tree control-flow nodes, counting conditionals, loops, exception handlers and comprehensions. Notebook cells had 43. The Python dependencies documented for collection, data processing, plotting and notebook execution were pySerial, NumPy, pandas, Matplotlib and a Jupyter kernel.

## Remediation and re-audit

The first repair round addressed F01–F09. The new tests reproduced the original behaviors before the fixes. After repair, all 29 tests passed. A separate check with an intentionally broken packaged loader passed the old test and failed the new isolated-process test.

### First re-audit findings

The independent re-audit reran the full suite and reviewed the publication guard, bundle contents and startup, firmware protocol, notebooks, data files, docs and repair diff. The data checks reproduced the baseline counts, hashes, sheet grouping and EDA summaries. Two findings remained before the next repair round.

| ID | Severity and location | Reproduction, cause and impact | Smallest correction and closure check |
| --- | --- | --- | --- |
| F10 | P2 · `scripts/development_data.py`, bundle guard | Set the final evaluation switch to true at the start of the later comparison cell and keep the input switch false. The packager accepts the notebook. Execution from an isolated bundle then fails on the missing test export. The guard counts writes only in the input cell. | Count writes to the switch across all code cells and retain the requirement for one direct false assignment in the input cell. Verify a later reassignment is refused and default bundle execution succeeds. |
| F11 | P3 · `tests/test_prepare_split.py`, end of file | `git diff --check` detects a trailing blank line left by test consolidation and returns a failure. | Remove the blank line and rerun the diff check. |

### Final re-audit and readiness

Closed F10 by checking assignments across every code cell. Its regression failed before the fix and passed afterward. Rechecked the entire change against the project requirements and the original failure cases using Ponytail Review. The final diff check passed after the test and report whitespace cleanup. The final pass found zero unresolved actionable issues within scope.

| Check | Final result |
| --- | --- |
| Full unittest suite | 30 passed. It covers frozen restore and replay, unchanged outputs on incompatible input, valid and damaged serial events, incomplete peer logs, positive frequencies and isolated bundle execution. |
| Fresh notebook kernels | All three notebooks ran from the repository root. The first re-audit also ran them from the notebooks directory. The development EDA ran from the extracted five-file bundle without any holdout measurement file or collection audit. |
| Data integrity and reproducibility | All 11 tracked data and audit artifacts match the baseline bytes. Both cleaning and split replay reproduced the committed outputs. Exactly 531 inputs appear once across the frozen 451 development and 80 test scans. |
| Fold integrity | Five folds of 94, 90, 89, 89 and 89 have all five classes. The 25 known development sheets stay intact in their assigned folds. Eleven reserved sheets have blank folds and zero known sheet overlap. |
| Preprocessing input | The verified development loader returns exactly 451 rows. Selecting its four sensor columns yields finite positive frequencies, with 451 targets and aligned integer folds 1–5. Metadata remains available for auditing and grouping. |
| Engineering and ML review | The original and repaired flows were traced from collection to development handoff. Confirmed redundancies were removed and the shared loader now uses the same hash check as publishing. Local documentation links resolve. Development analysis uses development measurements and the proposed learned transforms and resampling operate inside training folds. |

| Size measure | Baseline | Final |
| --- | ---: | ---: |
| Python script lines | 734 | 760 |
| Python script control-flow nodes | 105 | 111 |
| Notebook code lines | 652 | 651 |
| Notebook control-flow nodes | 43 | 43 |
| Dependencies in setup instructions | 5 | 5 |

The production growth comes from validating every frozen export before publishing and checking the bundle's evaluation switch across the notebook. The synthetic archive CLI test was removed. Algorithm coverage remains in the synthetic split tests, and the real collection covers archive replay.

**READY FOR PREPROCESSING**

The 250 historical scans still have unknown sheet IDs and colors. Their repeated positions can make five-fold development estimates optimistic, so use the 11 reserved sheets for a pilot assessment of unseen-sheet performance under the sampled conditions. The full repository and its history contain the held-out readings. Evaluation custody and use of the development bundle are part of the experimental protocol.

Physical measurements and live serial transport were outside this offline audit. Windows ran the tests and fresh kernels. The non-Windows lock path was inspected. The readiness check stopped at the preprocessing input contract.
