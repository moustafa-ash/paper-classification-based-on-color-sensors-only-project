"""Check the frozen loader and EDA with the held-out data withheld."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

from scripts import development_data as release


class DevelopmentDataTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in release.BUNDLE_FILES:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(release.ROOT / name, target)

    def test_bundle_and_default_notebook_without_any_holdout_files(self):
        bundle = self.root / "development.zip"
        release.write_bundle(bundle, self.root)
        extracted = self.root / "unpacked"
        with ZipFile(bundle) as archive:
            self.assertEqual(set(archive.namelist()), {path.as_posix() for path in release.BUNDLE_FILES})
            self.assertTrue({
                "notebooks/04_Preprocessing.ipynb", "scripts/preprocessing.py", "tests/test_preprocessing.py",
                "notebooks/05_Data_Augmentation.ipynb", "scripts/augmentation.py",
                "requirements-augmentation.txt", "tests/test_augmentation.py",
            }.issubset(archive.namelist()))
            for path in (release.PREPROCESSING_NOTEBOOK, release.AUGMENTATION_NOTEBOOK):
                notebook = json.loads(archive.read(path.as_posix()))
                self.assertTrue(all(not cell["outputs"] and cell["execution_count"] is None
                                    for cell in notebook["cells"] if cell["cell_type"] == "code"))
            archive.extractall(extracted)

        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", """
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
plt.show = lambda: plt.close("all")
notebook = json.loads(Path("notebooks/03_final_eda.ipynb").read_bytes())
scope = {}
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        assert cell["outputs"] == []
        exec(compile("".join(cell["source"]), cell["id"], "exec"), scope)
from scripts import development_data
assert Path(development_data.__file__).resolve().is_relative_to(Path.cwd().resolve())
assert len(scope["dev"]) == 451
assert scope["FINAL_EVALUATION_COMPLETE"] is False
figures = Path("images/figures")
expected = {f"{name}.{extension}" for name in (
    "03_development_sheet_coverage", "03_development_sensor_distributions",
    "03_development_channel_ratios",
) for extension in ("png", "pdf")}
assert {path.name for path in figures.iterdir()} == expected
assert all((figures / name).stat().st_size > 0 for name in expected)
"""],
            cwd=extracted, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Test measurements remain unopened", result.stdout)

    def test_bundle_rejects_enabled_final_comparison(self):
        notebook = self.root / release.EDA_NOTEBOOK
        content = notebook.read_bytes().replace(b"FINAL_EVALUATION_COMPLETE = False",
                                                b"FINAL_EVALUATION_COMPLETE = True")
        notebook.write_bytes(content)
        with self.assertRaisesRegex(ValueError, "Disable the final comparison"):
            release.write_bundle(self.root / "development.zip", self.root)

    def test_bundle_accepts_comment_on_disabled_comparison(self):
        notebook = self.root / release.EDA_NOTEBOOK
        notebook.write_bytes(notebook.read_bytes().replace(
            b"FINAL_EVALUATION_COMPLETE = False",
            b"FINAL_EVALUATION_COMPLETE = False  # Evaluation owner's switch",
        ))
        bundle = self.root / "development.zip"
        release.write_bundle(bundle, self.root)
        self.assertTrue(bundle.is_file())

    def test_bundle_rejects_a_second_assignment_enabling_comparison(self):
        notebook = self.root / release.EDA_NOTEBOOK
        notebook.write_bytes(notebook.read_bytes().replace(
            b"FINAL_EVALUATION_COMPLETE = False",
            b"FINAL_EVALUATION_COMPLETE = False\\nFINAL_EVALUATION_COMPLETE = True",
        ))
        with self.assertRaisesRegex(ValueError, "Disable the final comparison"):
            release.write_bundle(self.root / "development.zip", self.root)

    def test_bundle_rejects_a_later_cell_enabling_comparison(self):
        notebook = self.root / release.EDA_NOTEBOOK
        content = json.loads(notebook.read_bytes())
        comparison = next(cell for cell in content["cells"] if cell.get("id") == "heldout")
        comparison["source"].insert(0, "FINAL_EVALUATION_COMPLETE = True\n")
        notebook.write_text(json.dumps(content), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Disable the final comparison"):
            release.write_bundle(self.root / "development.zip", self.root)

    def test_missing_manifest_fails_instead_of_loading_legacy_snapshot(self):
        (self.root / release.MANIFEST).unlink()
        with self.assertRaisesRegex(ValueError, "Missing frozen release file: .*split_manifest"):
            release.load_development(self.root)

    def test_changed_sensor_or_manifest_bytes_fail_before_loading(self):
        for path, column, value in ((release.DEVELOPMENT, "red_hz", "1234.5"),
                                     (release.MANIFEST, "validation_fold", "99")):
            with self.subTest(path=path):
                target = self.root / path
                original = target.read_bytes()
                frame = pd.read_csv(target, dtype=str, keep_default_na=False)
                frame.loc[0, column] = value
                frame.to_csv(target, index=False, lineterminator="\n")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    release.load_development(self.root)
                target.write_bytes(original)

    def test_manifest_semantics_rejected_even_with_a_matching_hash(self):
        path = self.root / release.MANIFEST
        original = pd.read_csv(path, dtype=str, keep_default_na=False)
        known_index = original.index[original.sheet_id.ne("") & original.partition.eq("development")][0]
        test_index = original.index[original.partition.eq("test")][0]
        original_fold = original.loc[known_index, "validation_fold"]
        bad = [
            ({known_index: {"validation_fold": ""}}, "Development folds"),
            ({known_index: {"validation_fold": "99"}}, "Development folds"),
            ({known_index: {"validation_fold": str(int(original_fold) % 5 + 1)}}, "known sheet"),
            ({test_index: {"validation_fold": "1"}}, "test folds"),
            ({0: {"partition": "test", "validation_fold": ""},
              test_index: {"partition": "development", "validation_fold": "1"}}, "Invalid test source"),
            ({0: {"source_row": "2"}}, "exactly once"),
        ]
        for changes, reason in bad:
            with self.subTest(changes=changes):
                edited = original.copy()
                for index, fields in changes.items():
                    for column, value in fields.items():
                        edited.loc[index, column] = value
                edited.to_csv(path, index=False, lineterminator="\n")
                digest = sha256(path.read_bytes()).hexdigest()
                with patch.dict(release.FROZEN_SHA256, {release.MANIFEST: digest}):
                    with self.assertRaisesRegex(ValueError, reason):
                        release.load_development(self.root)
