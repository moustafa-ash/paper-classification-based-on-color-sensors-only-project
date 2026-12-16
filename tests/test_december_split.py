"""Regression checks for the frozen December 16 collection and split."""
import csv
import hashlib
import json
import shutil
import tempfile
import unittest
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from scripts import prepare_split as split
from scripts.data_collection import log_scans

DATA = split.ROOT / "data"


def records(path):
    with (DATA / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def source_key(row):
    return row["source_file"], int(row["source_row"])


class DecemberSplitTests(unittest.TestCase):
    def test_rehashed_training_cannot_replace_frozen_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = shutil.copytree(DATA, root / "data")
            training = data / "data_clean/training_scans_clean.csv"
            original = training.read_bytes()
            changed = original.replace(b"verified_ok", b"reviewed_ok", 1)
            self.assertNotEqual(changed, original)
            training.write_bytes(changed)
            audit = data / "audit/cleaning_audit_log.json"
            record = json.loads(audit.read_bytes())
            record["clean_sha256"] = hashlib.sha256(changed).hexdigest()
            audit.write_text(json.dumps(record), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                split.prepare(root)
            for name in ("data_clean/development_scans_clean.csv", "data_clean/test_scans_clean.csv",
                         "audit/split_manifest.csv", "audit/test_cleaning_audit_log.json"):
                self.assertEqual((data / name).read_bytes(), (DATA / name).read_bytes(), name)

    def test_every_source_record_is_preserved_once(self):
        self.assertEqual(hashlib.sha256((DATA / "data_raw" / split.BATCH).read_bytes()).hexdigest(),
                         split.FROZEN_BATCH_SHA256)
        originals = {}
        for name, count in [(split.TRAIN, 312), (split.BATCH, 219)]:
            rows = records("data_raw/" + name)
            self.assertEqual(len(rows), count)
            originals.update({(name, i): row for i, row in enumerate(rows, 1)})

        for partition, count in [("development", 451), ("test", 80)]:
            rows = records(f"data_clean/{partition}_scans_clean.csv")
            self.assertEqual(len(rows), count)
            for row in rows:
                raw = originals.pop(source_key(row))
                for field, value in raw.items():
                    if field in split.CHANNELS:
                        self.assertEqual(Decimal(row[field]), Decimal(value))
                    else:
                        self.assertEqual(row[field], value)
        self.assertFalse(originals)

    def test_frozen_partitions_and_folds(self):
        manifest = records("audit/split_manifest.csv")
        self.assertEqual(len(manifest), 531)
        assignments = {source_key(row): row for row in manifest}
        self.assertEqual(len(assignments), 531)
        sheets = defaultdict(set)
        fold_classes = defaultdict(set)
        test_sheets = defaultdict(set)
        for partition in ("development", "test"):
            for row in records(f"data_clean/{partition}_scans_clean.csv"):
                item = assignments.pop(source_key(row))
                self.assertEqual(item["partition"], partition)
                self.assertEqual((item["class"], item["sheet_id"]), (row["class"], row["sheet_id"]))
                fold = item["validation_fold"]
                if row["sheet_id"]:
                    sheets[row["sheet_id"]].add((partition, fold))
                if partition == "test":
                    self.assertEqual(row["source_file"], split.BATCH)
                    self.assertTrue(row["sheet_id"])
                    self.assertEqual(fold, "")
                    test_sheets[row["class"]].add(row["sheet_id"])
                else:
                    fold_classes[fold].add(row["class"])
        self.assertFalse(assignments)
        self.assertEqual(len(sheets), 36)
        self.assertTrue(all(len(groups) == 1 for groups in sheets.values()))
        self.assertEqual([len(test_sheets[label]) for label in split.PAPER_CLASSES], [2, 2, 3, 2, 2])
        self.assertEqual(fold_classes, {str(i): set(split.PAPER_CLASSES) for i in range(1, 6)})
        self.assertEqual(Counter(r["validation_fold"] for r in manifest),
                         {"1": 94, "2": 90, "3": 89, "4": 89, "5": 89, "": 80})

    def test_changed_batch_cannot_replace_frozen_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = shutil.copytree(DATA, root / "data")
            source = data / "data_raw" / split.BATCH
            original = source.read_bytes()
            changed = original.replace(b"TEST-BM01", b"TEST-BM10", 1)
            self.assertNotEqual(original, changed)
            source.write_bytes(changed)
            outputs = ("data_clean/development_scans_clean.csv", "data_clean/test_scans_clean.csv",
                       "audit/split_manifest.csv", "audit/test_cleaning_audit_log.json")
            with patch.object(split, "TEST_PATH", source), patch.object(split, "collection_session"), \
                    patch.object(split, "sheet_inventory"):
                for archive in (False, True):
                    with self.subTest(archive=archive):
                        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                            split.prepare(root, archive=archive)
                        for name in outputs:
                            self.assertEqual((data / name).read_bytes(), (DATA / name).read_bytes(), name)

    def test_archive_reproduces_committed_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("data_raw/training_scans.csv",
                         "data_clean/training_scans_clean.csv", "audit/cleaning_audit_log.json"):
                output = root / "data" / name
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(DATA / name, output)
            local_log = root / split.BATCH
            shutil.copyfile(DATA / "data_raw" / split.BATCH, local_log)
            with patch.object(split, "TEST_PATH", local_log), patch.multiple(
                log_scans, DATA_DIR=root, RAW_DIR=root / "data/data_raw",
                TRAIN_PATH=root / "train.csv", TEST_PATH=local_log,
            ):
                report = split.prepare(root, archive=True)
                self.assertEqual((root / "data/data_raw" / split.BATCH).read_bytes(), local_log.read_bytes())
                local_log.write_bytes(local_log.read_bytes().replace(b"TEST-BM01", b"TEST-BM10", 1))
                with self.assertRaisesRegex(ValueError, "already exists"):
                    split.prepare(root, archive=True)
            self.assertEqual(split.prepare(root), report)
            for name in ("data_clean/development_scans_clean.csv", "data_clean/test_scans_clean.csv",
                         "audit/split_manifest.csv", "audit/test_cleaning_audit_log.json"):
                self.assertEqual((root / "data" / name).read_bytes(), (DATA / name).read_bytes(), name)

            training = root / "data/data_clean/training_scans_clean.csv"
            changed = training.read_bytes().replace(b"verified_ok", b"stale_note", 1)
            self.assertNotEqual(changed, training.read_bytes())
            training.write_bytes(changed)
            with self.assertRaisesRegex(ValueError, "Training snapshot mismatch"):
                split.prepare(root)
