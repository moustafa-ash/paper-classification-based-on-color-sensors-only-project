"""Exercise all four strategies through the verified fold handoff."""

import csv
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from scripts.augmentation import _apply_gaussian_noise, prepare_fold
from scripts.development_data import CHANNELS, DEVELOPMENT, MANIFEST, ROOT, load_development


STRATEGIES = ("baseline", "class_weights", "smote", "gaussian")
SYNTHETIC_COUNTS = (163, 164, 163, 163, 163)


class TestAugmentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.development, cls.manifest = load_development()
        cls.sources = cls.development.source_file + ":" + cls.development.source_row.astype(str)

    def test_baseline(self):
        for fold in range(1, 6):
            with self.subTest(fold=fold):
                training = self.development[self.development.validation_fold != fold]
                prepared = prepare_fold(fold, "baseline")
                pd.testing.assert_frame_equal(prepared.X_train, training[CHANNELS], check_exact=True)
                pd.testing.assert_series_equal(prepared.y_train, training["class"])
                self.assertIsNone(prepared.class_weights)
                self.assertIsNone(prepared.provenance)

    def test_class_weights(self):
        for fold in range(1, 6):
            baseline = prepare_fold(fold, "baseline")
            weighted = prepare_fold(fold, "class_weights")
            counts = baseline.y_train.value_counts()
            pd.testing.assert_frame_equal(weighted.X_train, baseline.X_train, check_exact=True)
            pd.testing.assert_series_equal(weighted.y_train, baseline.y_train)
            self.assertEqual(
                weighted.class_weights,
                {label: len(baseline.y_train) / (len(counts) * count) for label, count in counts.items()},
            )

    def test_smote_balance(self):
        self.check_balance("smote")

    def test_gaussian_balance(self):
        self.check_balance("gaussian")

    def check_balance(self, strategy):
        for fold, expected in enumerate(SYNTHETIC_COUNTS, 1):
            with self.subTest(fold=fold, strategy=strategy):
                prepared = prepare_fold(fold, strategy)
                training = self.development[self.development.validation_fold != fold]
                counts = training["class"].value_counts()
                target = counts.max()
                self.assertEqual(prepared.y_train.value_counts().to_dict(), dict.fromkeys(counts.index, target))
                self.assertEqual(len(prepared.X_train) - len(training), expected)
                self.assertEqual(prepared.provenance["class"].value_counts().to_dict(),
                                 {label: target - count for label, count in counts.items() if count < target})

    def test_valid_frequencies_and_original_samples(self):
        for fold in range(1, 6):
            baseline = prepare_fold(fold, "baseline")
            n = len(baseline.X_train)
            for strategy in ("smote", "gaussian"):
                with self.subTest(fold=fold, strategy=strategy):
                    prepared = prepare_fold(fold, strategy)
                    x = prepared.X_train.to_numpy()
                    self.assertTrue(np.isfinite(x).all())
                    self.assertTrue((x > 0).all())
                    np.testing.assert_array_equal(x[:n], baseline.X_train.to_numpy())
                    np.testing.assert_array_equal(prepared.y_train.iloc[:n], baseline.y_train)
                    self.assertEqual(list(prepared.X_train.columns), CHANNELS)

    def test_reproducibility(self):
        for strategy in ("smote", "gaussian"):
            for fold in range(1, 6):
                with self.subTest(fold=fold, strategy=strategy):
                    first = prepare_fold(fold, strategy, random_state=42)
                    again = prepare_fold(fold, strategy, random_state=42)
                    different = prepare_fold(fold, strategy, random_state=43)
                    pd.testing.assert_frame_equal(first.X_train, again.X_train, check_exact=True)
                    pd.testing.assert_series_equal(first.y_train, again.y_train)
                    pd.testing.assert_frame_equal(first.provenance, again.provenance, check_exact=True)
                    self.assertFalse(first.X_train.equals(different.X_train))

    def test_validation_is_real_and_unchanged(self):
        for fold in range(1, 6):
            validation = self.development[self.development.validation_fold == fold]
            for strategy in STRATEGIES:
                with self.subTest(fold=fold, strategy=strategy):
                    prepared = prepare_fold(fold, strategy)
                    pd.testing.assert_frame_equal(prepared.X_validation, validation[CHANNELS], check_exact=True)
                    pd.testing.assert_series_equal(prepared.y_validation, validation["class"])

    def test_returned_features_and_labels_are_independent(self):
        baseline = prepare_fold(1, "baseline")
        changed = prepare_fold(1, "baseline")
        changed.X_train.iloc[0, 0] = 999
        changed.y_train.iloc[0] = "changed"
        again = prepare_fold(1, "baseline")
        pd.testing.assert_frame_equal(again.X_train, baseline.X_train, check_exact=True)
        pd.testing.assert_series_equal(again.y_train, baseline.y_train)

    def test_invalid_fold(self):
        for fold in (0, 6, 1.0, 2.5, "1", True, np.bool_(True)):
            with self.subTest(fold=fold), self.assertRaisesRegex(ValueError, "integer from 1 to 5"):
                prepare_fold(fold, "smote")

    def test_invalid_strategy(self):
        with self.assertRaisesRegex(ValueError, "Unknown augmentation strategy"):
            prepare_fold(1, "unknown")

    def test_invalid_noise_parameter(self):
        prepared = prepare_fold(1, "baseline")
        for noise in (0, -0.02, np.nan, np.inf):
            with self.subTest(noise=noise), self.assertRaisesRegex(ValueError, "standard deviation"):
                _apply_gaussian_noise(prepared.X_train, prepared.y_train, self.sources.loc[prepared.y_train.index],
                                      1, noise_std=noise)

    def test_caller_cannot_supply_features_labels_or_sources(self):
        for name, value in (
            ("X_train", self.development[CHANNELS + ["validation_fold"]]),
            ("y_train", self.development["class"].iloc[::-1]),
            ("source_ids", self.sources),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(TypeError, "unexpected keyword"):
                prepare_fold(1, "smote", **{name: value})

    def test_modified_release_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for path in (DEVELOPMENT, MANIFEST):
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / path, target)
            prepare_fold(1, "smote", root=root)

            target = root / DEVELOPMENT
            original = target.read_bytes()
            with target.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            holdout = self.manifest[self.manifest.partition.eq("test")].iloc[0]
            validation = self.development[self.development.validation_fold.eq(1)].iloc[0]
            for prohibited in (validation, holdout):
                with self.subTest(source=prohibited.source_row):
                    edited = [dict(row) for row in rows]
                    edited[0].update(source_file=prohibited.source_file, source_row=prohibited.source_row)
                    with target.open("w", encoding="utf-8", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                        writer.writeheader()
                        writer.writerows(edited)
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        prepare_fold(1, "gaussian", root=root)
                    target.write_bytes(original)

    def test_gaussian_provenance(self):
        self.check_provenance("gaussian", ["source_id"])

    def test_smote_provenance(self):
        self.check_provenance("smote", ["source_id_a", "source_id_b"])

    def check_provenance(self, strategy, parents):
        holdout = self.manifest.loc[self.manifest.partition.eq("test")]
        reserved = set(holdout.source_file + ":" + holdout.source_row.astype(str))
        seen = set()
        for fold, expected in enumerate(SYNTHETIC_COUNTS, 1):
            with self.subTest(fold=fold, strategy=strategy):
                mask = self.development.validation_fold.ne(fold)
                lookup = self.development.loc[mask].set_axis(self.sources.loc[mask])
                prepared = prepare_fold(fold, strategy)
                provenance = prepared.provenance
                self.assertEqual(len(provenance), expected)
                self.assertTrue(provenance.synthetic_id.is_unique)
                self.assertTrue(seen.isdisjoint(provenance.synthetic_id))
                seen.update(provenance.synthetic_id)
                self.assertTrue(provenance.fold.eq(fold).all())
                for column in parents:
                    self.assertTrue(provenance[column].isin(lookup.index).all())
                    self.assertTrue(reserved.isdisjoint(provenance[column]))
                    np.testing.assert_array_equal(provenance[column].map(lookup["class"]), provenance["class"])
                a = lookup.loc[provenance[parents[0]], CHANNELS].to_numpy()
                if strategy == "smote":
                    b = lookup.loc[provenance[parents[1]], CHANNELS].to_numpy()
                    self.assertTrue(provenance["lambda"].between(0, 1).all())
                    reconstructed = a + provenance["lambda"].to_numpy()[:, None] * (b - a)
                else:
                    self.assertTrue(provenance.relative_noise_std.eq(0.02).all())
                    reconstructed = a + provenance[[f"{channel}_noise" for channel in CHANNELS]].to_numpy()
                np.testing.assert_allclose(reconstructed, prepared.X_train.iloc[len(lookup):], rtol=1e-10, atol=1e-8)
                np.testing.assert_array_equal(provenance["class"], prepared.y_train.iloc[len(lookup):])
        self.assertEqual(len(seen), 816)


if __name__ == "__main__":
    unittest.main()
