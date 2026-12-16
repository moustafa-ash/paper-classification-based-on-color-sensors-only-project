"""Regression tests for the December 14 cleaning notebook, using disposable inputs."""

import csv
import io
import json
import shutil
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RAW = Path("data/data_raw/training_scans.csv")
ORIGINAL = Path("data/data_raw/paper_scans.csv")
BATCH = Path("data/data_raw/paper_scans_train_2026-12-14.csv")
CSV = Path("data/data_clean/training_scans_clean.csv")
AUDIT = Path("data/audit/cleaning_audit_log.json")


class CleaningTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / RAW.parent).mkdir(parents=True)
        for path in (RAW, ORIGINAL, BATCH):
            shutil.copyfile(ROOT / path, self.root / path)
        with (self.root / RAW).open(newline="", encoding="utf-8") as stream:
            self.rows = list(csv.reader(stream))  # Header at 0, data records at 1–312.

    def run_cells(self):
        notebook = json.loads((ROOT / "notebooks/02_clean.ipynb").read_text(encoding="utf-8"))
        namespace = {"display": lambda *args: None}
        with chdir(self.root), redirect_stdout(io.StringIO()):
            for number, cell in enumerate(notebook["cells"], 1):
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), f"cell {number}", "exec"), namespace)

    def write_rows(self):
        with (self.root / RAW).open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream, lineterminator="\n").writerows(self.rows)

    def assert_rejected(self):
        self.write_rows()
        with self.assertRaises((AssertionError, ValueError)):
            self.run_cells()
        self.assertFalse((self.root / CSV).exists())
        self.assertFalse((self.root / AUDIT).exists())

    def test_swapped_valid_sheet_color_pairs(self):
        self.rows[251][6:], self.rows[257][6:] = self.rows[257][6:], self.rows[251][6:]
        self.assert_rejected()

    def test_wrong_recorded_metadata(self):
        for field, value in [(6, "CB01"), (7, "black")]:
            with self.subTest(field=field):
                original = self.rows[251][field]
                self.rows[251][field] = value
                self.assert_rejected()
                self.rows[251][field] = original

    def test_moved_unknown_metadata(self):
        self.rows[1][6:], self.rows[251][6:] = self.rows[251][6:], self.rows[1][6:]
        self.assert_rejected()

    def test_invalid_frequency_and_timestamp(self):
        for field, value in [(2, "inf"), (5, "0"), (0, " "), (0, "2026-02-30T13:00:00+02:00"),
                             (0, "2026-12-11T22:21:58.382")]:
            with self.subTest(value=value):
                original = self.rows[1][field]
                self.rows[1][field] = value
                self.assert_rejected()
                self.rows[1][field] = original

    def test_historical_eda_rejects_negative_color_frequency(self):
        self.rows[1][2] = "-1"
        self.write_rows()
        notebook = json.loads((ROOT / "notebooks/01_initial_eda.ipynb").read_bytes())
        cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
        scope = {}
        with chdir(self.root), redirect_stdout(io.StringIO()), patch("IPython.display.display"):
            exec(cells["f5975d8c"], scope)
            with self.assertRaisesRegex(AssertionError, "nonpositive"):
                exec(cells["371aff58"], scope)

    def test_changed_constituent_frequency_is_rejected(self):
        for index in (1, 251):
            with self.subTest(source_row=index):
                original = self.rows[index][2]
                self.rows[index][2] = str(float(original) + 1)
                self.write_rows()
                with self.assertRaisesRegex(ValueError, rf"training source rows \[{index}\]"):
                    self.run_cells()
                self.assertFalse((self.root / CSV).exists())
                self.rows[index][2] = original

    def test_normalized_duplicate_and_text_changes_are_logged(self):
        self.rows[3][0] = " 2026-12-11T20:23:35.994Z "  # Same instant as record 2.
        self.rows[251][7] = " Yellow "
        with (self.root / ORIGINAL).open(encoding="utf-8", newline="") as stream:
            original = list(csv.reader(stream))
        original[3][0] = self.rows[3][0].strip()
        with (self.root / ORIGINAL).open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(original)
        self.write_rows()
        self.run_cells()
        log = json.loads((self.root / AUDIT).read_bytes())
        self.assertEqual(log["review_findings"]["normalized_timestamp_duplicate_source_rows"], [2, 3])
        steps = {step["operation"]: step for step in log["transformations"]}
        self.assertEqual(steps["standardize_timestamp"]["affected_source_rows"], [3])
        self.assertEqual(steps["standardize_recorded_sheet_metadata"]["affected_source_rows"], [251])

    def test_audit_distinguishes_processing_changes_and_flags(self):
        self.run_cells()
        log = json.loads((self.root / AUDIT).read_bytes())
        steps = {step["operation"]: step for step in log["transformations"]}
        for step in steps.values():
            self.assertTrue(step.get("reason") and step.get("rule"), step["operation"])
            self.assertEqual(step["processed_row_count"], 312)
        self.assertEqual(steps["sensor_numeric_dtype"]["affected_source_rows"], [])
        self.assertEqual(steps["add_audit_note"]["affected_source_rows"], list(range(1, 313)))
        self.assertEqual(steps["add_audit_note"]["flagged_source_rows"], [1, 6, 7, 33, 37, 41])

    def test_sensor_precision_and_reproducible_exports(self):
        before = (self.root / RAW).read_bytes()
        self.run_cells()
        self.assertEqual((self.root / RAW).read_bytes(), before)
        with (self.root / CSV).open(newline="", encoding="utf-8") as stream:
            rows = list(csv.reader(stream))
        self.assertEqual([r[1:-1] for r in rows], self.rows)
        for path in (CSV, AUDIT):
            with self.subTest(path=path):
                self.assertEqual((self.root / path).read_bytes(), (ROOT / path).read_bytes())
