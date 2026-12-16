
"""Automated tests for class imbalance and augmentation."""

import unittest

import numpy as np
import pandas as pd

from scripts.augmentation import (
    apply_smote_with_provenance,
    apply_gaussian_noise_with_provenance
)

from scripts.development_data import (
    CHANNELS,
    load_development
)

from scripts.augmentation import (
    apply_baseline,
    get_class_weights,
    apply_smote,
    apply_gaussian_noise
)


class TestAugmentation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        development, _ = load_development()

        cls.X = development[CHANNELS].copy()
        cls.y = development["class"].copy()
        cls.folds = development["validation_fold"].copy()

    def get_training_data(self, fold):

        mask = self.folds != fold

        return (
            self.X.loc[mask].copy(),
            self.y.loc[mask].copy()
        )

    # Test 1: Baseline preserves original data

    def test_baseline(self):

        for fold in sorted(self.folds.unique()):

            X_train, y_train = self.get_training_data(fold)

            X_base, y_base = apply_baseline(
                X_train, y_train
            )

            pd.testing.assert_frame_equal(
                X_base, X_train
            )

            pd.testing.assert_series_equal(
                y_base, y_train
            )

    # Test 2: Class weights are correct

    def test_class_weights(self):

        for fold in sorted(self.folds.unique()):

            _, y_train = self.get_training_data(fold)

            weights = get_class_weights(y_train)

            counts = y_train.value_counts()

            self.assertEqual(len(weights), len(counts))

            for label, count in counts.items():

                expected = len(y_train) / (
                    len(counts) * count
                )

                self.assertAlmostEqual(
                    weights[label], expected
                )

    # Test 3: SMOTE balances all classes

    def test_smote_balance(self):

        for fold in sorted(self.folds.unique()):

            X_train, y_train = self.get_training_data(fold)

            X_aug, y_aug = apply_smote(
                X_train, y_train
            )

            counts = y_aug.value_counts()

            self.assertEqual(len(counts), 5)
            self.assertEqual(counts.nunique(), 1)

            self.assertEqual(
                counts.iloc[0],
                y_train.value_counts().max()
            )

            self.assertEqual(len(X_aug), len(y_aug))

    # Test 4: Gaussian noise balances all classes

    def test_gaussian_balance(self):

        for fold in sorted(self.folds.unique()):

            X_train, y_train = self.get_training_data(fold)

            X_aug, y_aug = apply_gaussian_noise(
                X_train, y_train
            )

            counts = y_aug.value_counts()

            self.assertEqual(len(counts), 5)
            self.assertEqual(counts.nunique(), 1)

            self.assertEqual(
                counts.iloc[0],
                y_train.value_counts().max()
            )

            self.assertEqual(len(X_aug), len(y_aug))

    # Test 5: Sensor frequencies remain valid

    def test_valid_frequencies(self):

        for fold in sorted(self.folds.unique()):

            X_train, y_train = self.get_training_data(fold)

            for method in [
                apply_smote,
                apply_gaussian_noise
            ]:

                X_aug, _ = method(X_train, y_train)

                self.assertTrue(
                    np.isfinite(X_aug.to_numpy()).all()
                )

                self.assertTrue(
                    (X_aug.to_numpy() > 0).all()
                )

    # Test 6: Original samples are preserved

    def test_original_samples_preserved(self):

        for fold in sorted(self.folds.unique()):

            X_train, y_train = self.get_training_data(fold)

            for method in [
                apply_smote,
                apply_gaussian_noise
            ]:

                X_aug, y_aug = method(X_train, y_train)

                np.testing.assert_array_equal(
                    X_aug.iloc[:len(X_train)].to_numpy(),
                    X_train.to_numpy()
                )

                np.testing.assert_array_equal(
                    y_aug.iloc[:len(y_train)].to_numpy(),
                    y_train.to_numpy()
                )

    # Test 7: Reproducibility

    def test_reproducibility(self):

        for fold in sorted(self.folds.unique()):

            X_train, y_train = self.get_training_data(fold)

            for method in [
                apply_smote,
                apply_gaussian_noise
            ]:

                X_first, y_first = method(
                    X_train, y_train,
                    random_state=42
                )

                X_second, y_second = method(
                    X_train, y_train,
                    random_state=42
                )

                pd.testing.assert_frame_equal(
                    X_first, X_second
                )

                pd.testing.assert_series_equal(
                    y_first, y_second
                )

    # Test 8: Validation rows are excluded from inputs

    def test_fold_separation(self):

        for fold in sorted(self.folds.unique()):

            train_indices = self.X.loc[
                self.folds != fold
            ].index

            validation_indices = self.X.loc[
                self.folds == fold
            ].index

            self.assertEqual(
                len(
                    train_indices.intersection(
                        validation_indices
                    )
                ),
                0
            )

            self.assertEqual(
                len(train_indices) + len(validation_indices),
                len(self.X)
            )

    # Test 9: Input data is not modified

    def test_input_immutability(self):

        for fold in sorted(self.folds.unique()):

            X_train, y_train = self.get_training_data(fold)

            X_original = X_train.copy(deep=True)
            y_original = y_train.copy(deep=True)

            for method in [
                apply_baseline,
                apply_smote,
                apply_gaussian_noise
            ]:

                method(X_train, y_train)

                pd.testing.assert_frame_equal(
                    X_train, X_original
                )

                pd.testing.assert_series_equal(
                    y_train, y_original
                )

    # Test 10: Invalid noise parameters are rejected

    def test_invalid_noise_parameter(self):

        X_train, y_train = self.get_training_data(1)

        for invalid_noise in [
            0, -0.02, np.nan, np.inf
        ]:

            with self.assertRaises(ValueError):

                apply_gaussian_noise(
                    X_train,
                    y_train,
                    noise_std=invalid_noise
                )


    def get_provenance_data(self, fold):

        development, _ = load_development()

        train_mask = development["validation_fold"] != fold
        val_mask = development["validation_fold"] == fold

        X_train = development.loc[
            train_mask, CHANNELS
        ].copy()

        y_train = development.loc[
            train_mask, "class"
        ].copy()

        source_ids = (
            development["source_file"].astype(str)
            + ":"
            + development["source_row"].astype(str)
        )

        train_sources = source_ids.loc[train_mask]
        validation_sources = source_ids.loc[val_mask]

        return (
            X_train,
            y_train,
            train_sources,
            validation_sources
        )

    def test_gaussian_provenance(self):

        for fold in range(1, 6):

            with self.subTest(fold=fold):

                X, y, sources, validation = (
                    self.get_provenance_data(fold)
                )

                X_aug, y_aug, provenance = (
                    apply_gaussian_noise_with_provenance(
                        X, y, sources, fold
                    )
                )

                self.assertEqual(
                    len(provenance),
                    len(X_aug) - len(X)
                )

                self.assertTrue(
                    provenance["synthetic_id"].is_unique
                )

                self.assertTrue(
                    provenance["source_id"].isin(sources).all()
                )

                self.assertFalse(
                    provenance["source_id"].isin(validation).any()
                )

                lookup = X.copy()
                lookup.index = sources.to_numpy()

                originals = lookup.loc[
                    provenance["source_id"]
                ].to_numpy(dtype=float)

                noise_columns = [
                    f"{channel}_noise"
                    for channel in CHANNELS
                ]

                reconstructed = (
                    originals
                    + provenance[noise_columns].to_numpy()
                )

                np.testing.assert_allclose(
                    reconstructed,
                    X_aug.iloc[len(X):].to_numpy(),
                    rtol=1e-10,
                    atol=1e-8
                )

    def test_smote_provenance(self):

        for fold in range(1, 6):

            with self.subTest(fold=fold):

                X, y, sources, validation = (
                    self.get_provenance_data(fold)
                )

                X_aug, y_aug, provenance = (
                    apply_smote_with_provenance(
                        X, y, sources, fold
                    )
                )

                self.assertEqual(
                    len(provenance),
                    len(X_aug) - len(X)
                )

                self.assertTrue(
                    provenance["synthetic_id"].is_unique
                )

                for column in [
                    "source_id_a",
                    "source_id_b"
                ]:

                    self.assertTrue(
                        provenance[column].isin(sources).all()
                    )

                    self.assertFalse(
                        provenance[column].isin(validation).any()
                    )

                self.assertTrue(
                    provenance["lambda"].between(0, 1).all()
                )

                lookup = X.copy()
                lookup.index = sources.to_numpy()

                parent_a = lookup.loc[
                    provenance["source_id_a"]
                ].to_numpy(dtype=float)

                parent_b = lookup.loc[
                    provenance["source_id_b"]
                ].to_numpy(dtype=float)

                coefficients = (
                    provenance["lambda"]
                    .to_numpy()[:, None]
                )

                reconstructed = (
                    parent_a
                    + coefficients * (parent_b - parent_a)
                )

                np.testing.assert_allclose(
                    reconstructed,
                    X_aug.iloc[len(X):].to_numpy(),
                    rtol=1e-10,
                    atol=1e-8
                )

    def test_independent_holdout_exclusion(self):

        development, manifest = load_development()

        manifest_ids = (
            manifest["source_file"].astype(str)
            + ":"
            + manifest["source_row"].astype(str)
        )

        development_ids = set(
            manifest_ids.loc[
                manifest["partition"] == "development"
            ]
        )

        holdout_ids = set(
            manifest_ids.loc[
                manifest["partition"] == "test"
            ]
        )

        actual_ids = set(
            development["source_file"].astype(str)
            + ":"
            + development["source_row"].astype(str)
        )

        self.assertEqual(len(development_ids), 451)
        self.assertEqual(len(holdout_ids), 80)

        self.assertTrue(
            development_ids.isdisjoint(holdout_ids)
        )

        self.assertEqual(actual_ids, development_ids)



if __name__ == "__main__":
    unittest.main()
