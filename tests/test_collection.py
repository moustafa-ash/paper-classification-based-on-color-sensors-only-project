"""Replay the logger protocol without a serial device or real collection files."""

import csv
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.data_collection import log_scans as logger


class CollectionTests(unittest.TestCase):
    def test_both_local_logs_need_a_complete_final_line(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            train, test = root / "train.csv", root / "test.csv"
            partial = (",".join(logger.COLUMNS) +
                       "\n2026-12-16T12:00:00+02:00,cardboard,1,2,3,4,C1,b")
            with patch.multiple(logger, RAW_DIR=root, TRAIN_PATH=train, TEST_PATH=test):
                for path in (train, test):
                    with self.subTest(path=path.name):
                        path.write_bytes(partial.encode())
                        try:
                            with self.assertRaisesRegex(ValueError, "unfinished final line"):
                                logger.sheet_inventory()
                        finally:
                            path.unlink()

    def test_corrupt_record_clears_scan_and_new_begin_recovers(self):
        labels = SimpleQueue()
        labels.put("cardboard, C1, brown")
        frames = iter([b"SCAN_BEGIN\r\n", b"SC_N,40,0,60,170\r\n",
                       b"SCAN,10,20,30,60\r\n", b"SCAN_BEGIN\r\n",
                       b"SCAN,12,24", b",36,72\r\n"])

        class SerialReplay:
            def read_until(self, size):
                frame = next(frames, b"")
                if not frame:
                    labels.put(None)
                return frame

        output = StringIO()
        with redirect_stdout(StringIO()):
            logger.collect_scans(SerialReplay(), output, logger.prepare_csv(output), labels, {}, {})
        rows = list(csv.DictReader(StringIO(output.getvalue())))
        self.assertEqual([(row["sheet_id"], row["red_hz"]) for row in rows], [("C1", "12.0")])
