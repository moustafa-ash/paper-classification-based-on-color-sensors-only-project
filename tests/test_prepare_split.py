"""Use synthetic collection records only in memory or in a temporary project."""
import csv
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts import prepare_split as split
from scripts.data_collection import log_scans


def sample(sizes=(10, 10, 10), labels=split.PAPER_CLASSES):
    rows = []
    for i, label in enumerate(labels):
        for j, count in enumerate(sizes):
            for k in range(count):
                instant = datetime(2026, 12, 16, tzinfo=timezone.utc) + timedelta(seconds=len(rows))
                rows.append([instant.isoformat(), label, str(100 + k), "120", "130", "350",
                             f"TEST-{i}-{j}", "blue" if k % 2 else "red"])
    return rows


def encode(rows):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(split.COLUMNS)
    writer.writerows(rows)
    return buf.getvalue().encode()


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = pd.read_csv(split.ROOT / "data/data_clean/training_scans_clean.csv",
                                   keep_default_na=False)

    def test_whole_sheets_and_reproducibility(self):
        batch, _ = split.clean_batch(encode(sample()), self.training)
        dev, test, assignments = split.build_split(self.training, batch)
        self.assertEqual(len(test), 100)  # floor of ten sheets overrides a 69.3-scan target
        self.assertEqual(len(dev), 362)
        self.assertEqual(test.groupby("class").sheet_id.nunique().tolist(), [2] * 5)
        self.assertEqual((dev.sheet_id == "").sum(), 250)
        self.assertTrue(set(dev.sheet_id).isdisjoint(test.sheet_id))
        self.assertTrue(assignments.loc[test.index, "validation_fold"].isna().all())
        self.assertTrue(assignments.loc[dev.index, "validation_fold"].between(1, 5).all())
        known = assignments[assignments.sheet_id != ""]
        self.assertTrue((known.groupby("sheet_id").validation_fold.nunique() <= 1).all())
        self.assertEqual(set(assignments.index), set(dev.index) | set(test.index))
        batch[split.CHANNELS] *= 3
        pd.testing.assert_frame_equal(assignments, split.build_split(self.training, batch)[2])

    def test_closest_feasible_total_and_sparse_classes(self):
        rows = sample((5, 10, 15, 20, 30), split.PAPER_CLASSES[:2])
        rows.extend(sample((4,), split.PAPER_CLASSES[2:3]))
        for row in rows[-4:]:
            row[6] = "SPARSE"
            row[0] = row[0].replace("2026-12-16", "2026-12-17")
        batch, _ = split.clean_batch(encode(rows), self.training)
        _, test, _ = split.build_split(self.training, batch)
        self.assertEqual(len(test), 69)  # 71.4 target, feasible neighbors 69 and 74
        self.assertIn("SPARSE", set(test.sheet_id))
        self.assertEqual(test["class"].nunique(), 3)

    def test_reject_invalid_records(self):
        for index, value in [(0, "2026-12-16T00:00:00"), (0, "bad+02:00"), (1, "other"),
                             (2, "0"), (3, "NaN"), (4, "inf"), (5, "-1"),
                             (6, " c01 "), (6, "two ids"), (7, "  ")]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                rows = sample((2,), split.PAPER_CLASSES[:1])
                rows[0][index] = value
                split.clean_batch(encode(rows), self.training)
        rows = sample((2,), split.PAPER_CLASSES[:1])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            rows[1][1] = "cardboard"
            split.clean_batch(encode(rows), self.training)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            rows[1] = ["2026-12-16T02:00:00+02:00", *rows[0][1:]]
            split.clean_batch(encode(rows), self.training)
        original = self.training.iloc[0]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            rows[0][:6] = original[list(split.COLUMNS[:6])].tolist()
            split.clean_batch(encode(rows[:1]), self.training)

    def test_incomplete_logs_are_rejected(self):
        rows = sample((1,), split.PAPER_CLASSES[:1])
        for content in (encode([]), encode(rows).rstrip(), encode([rows[0][:-1]]),
                        encode(rows).replace(b"red_hz", b"red")):
            with self.subTest(content=content), self.assertRaises(ValueError):
                split.clean_batch(content, self.training)

    def test_archived_test_ids_stay_reserved_in_a_fresh_checkout(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder)
            content = encode(sample((1,), split.PAPER_CLASSES[:1]))
            (raw / split.BATCH).write_bytes(content)
            with patch.object(log_scans, "RAW_DIR", raw), patch.object(log_scans, "TRAIN_PATH", raw / "new.csv"), \
                    patch.object(log_scans, "TEST_PATH", raw / "local.csv"):
                self.assertEqual(log_scans.sheet_inventory()[1], {"TEST-0-0": "black matte paper"})
                (raw / "new.csv").write_bytes(content)
                with self.assertRaisesRegex(ValueError, "both datasets"):
                    log_scans.sheet_inventory()

    def test_flags_and_normalization(self):
        rows = sample((2,), split.PAPER_CLASSES[:1])
        rows[0][1], rows[0][6], rows[0][7] = " Black Matte Paper ", " test-0-0 ", " RED "
        rows[0][5] = "20"
        rows.append([rows[1][0], *rows[0][1:]])
        batch, audit = split.clean_batch(encode(rows), self.training)
        self.assertEqual(len(batch), 3)
        self.assertEqual(batch.loc[0, "color"], "red")
        self.assertEqual(audit["normalized_source_rows"]["sheet_id"], [1, 3])
        self.assertEqual(audit["review_source_rows"]["physics_ratio_review"], [1, 3])
        self.assertEqual(audit["review_source_rows"]["timestamp_review"], [2, 3])
        self.assertEqual(audit["review_source_rows"]["signature_review"], [1, 3])

    def test_archive_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ["data_raw/training_scans.csv", "data_clean/training_scans_clean.csv",
                         "audit/cleaning_audit_log.json"]:
                dest = root / "data" / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(split.ROOT / "data" / name, dest)
            log = root / "local.csv"
            log.write_bytes(encode(sample()))
            # Pin this synthetic collection for both archival and replay.
            digest = hashlib.sha256(log.read_bytes()).hexdigest()
            self.enterContext(patch.object(split, "FROZEN_BATCH_SHA256", digest))
            with patch.object(split, "TEST_PATH", log), patch.object(split, "collection_session"), \
                    patch.object(split, "sheet_inventory"):
                report = split.prepare(root, archive=True)
                self.assertEqual((root / "data/data_raw" / split.BATCH).read_bytes(), log.read_bytes())
                log.write_bytes(encode(sample((1,))))
                with self.assertRaisesRegex(ValueError, "already exists"):
                    split.prepare(root, archive=True)
            manifest = root / "data/audit/split_manifest.csv"
            first = manifest.read_bytes()
            self.assertEqual(split.prepare(root), report)
            self.assertEqual(manifest.read_bytes(), first)
            audit = json.loads((root / "data/audit/test_cleaning_audit_log.json").read_text())
            self.assertEqual(audit["row_counts"]["after"], 150)
            self.assertEqual(len(pd.read_csv(manifest)), 462)
            exports = pd.concat([pd.read_csv(root / f"data/data_clean/{name}_scans_clean.csv")
                                 for name in ("development", "test")])
            self.assertFalse(exports.duplicated(["source_file", "source_row"]).any())
            replay = exports.loc[exports.source_file == split.BATCH].sort_values("source_row")
            source = pd.read_csv(root / "data/data_raw" / split.BATCH)
            pd.testing.assert_frame_equal(replay[source.columns].reset_index(drop=True), source,
                                          check_dtype=False, check_exact=True)
