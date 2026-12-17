"""Automated tests for sensor preprocessing."""

import unittest
import pickle

import numpy as np
import pandas as pd
from importlib.util import find_spec

from scripts.development_data import (
    CHANNELS,
    load_development
)

from scripts.preprocessing import (
    FEATURE_SETS,
    SCALING_METHODS,
    engineer_features,
    select_features,
    build_preprocessor,
    preprocess_fold
)


class TestPreprocessing(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        development, _ = load_development()

        cls.X = development[CHANNELS].copy()
        cls.y = development["class"].copy()
        cls.folds = development["validation_fold"].copy()
        cls.development = development.copy()

    # Test 1: Feature engineering dimensions

    def test_feature_engineering_shape(self):

        result = engineer_features(self.X)

        self.assertEqual(result.shape, (451, 11))
        self.assertTrue(result.index.equals(self.X.index))

    # Test 2: Original values remain unchanged

    def test_original_features_preserved(self):

        result = engineer_features(self.X)

        np.testing.assert_array_equal(
            result[CHANNELS].to_numpy(),
            self.X.to_numpy()
        )

    # Test 3: RGB proportions are valid

    def test_rgb_proportions(self):

        result = engineer_features(self.X)

        proportions = result[
            [
                "red_proportion",
                "green_proportion",
                "blue_proportion"
            ]
        ]

        self.assertTrue(
            (proportions > 0).all().all()
        )

        self.assertTrue(
            (proportions < 1).all().all()
        )

        np.testing.assert_allclose(
            proportions.sum(axis=1),
            np.ones(len(self.X))
        )

    # Test 4: Derived feature formulas

    def test_derived_feature_formulas(self):

        result = engineer_features(self.X)

        rgb_sum = (
            self.X["red_hz"]
            + self.X["green_hz"]
            + self.X["blue_hz"]
        )

        for color in ["red", "green", "blue"]:

            np.testing.assert_allclose(
                result[f"{color}_proportion"],
                self.X[f"{color}_hz"] / rgb_sum
            )

            np.testing.assert_allclose(
                result[f"{color}_clear_ratio"],
                self.X[f"{color}_hz"]
                / self.X["clear_hz"]
            )

        np.testing.assert_allclose(
            result["rgb_sum_clear_ratio"],
            rgb_sum / self.X["clear_hz"]
        )

    # Test 5: Feature sets

    def test_feature_sets(self):

        for name, columns in FEATURE_SETS.items():

            with self.subTest(feature_set=name):

                result = select_features(
                    self.X,
                    feature_set=name
                )

                self.assertEqual(
                    list(result.columns),
                    columns
                )

                self.assertEqual(
                    result.shape,
                    (451, len(columns))
                )

    # Test 6: Metadata exclusion

    def test_metadata_exclusion(self):

        for name, columns in FEATURE_SETS.items():

            result = select_features(
                self.development,
                feature_set=name
            )

            self.assertEqual(
                list(result.columns),
                columns
            )

            pd.testing.assert_frame_equal(
                result,
                select_features(self.X, name)
            )

    # Test 7: Invalid sensor readings

    def test_invalid_sensor_readings(self):

        for value in [0, -1, np.nan, np.inf]:

            invalid = self.X.copy()

            invalid.loc[invalid.index[0], "red_hz"] = value

            with self.assertRaises(ValueError):

                engineer_features(invalid)

    # Test 8: Missing sensor columns

    def test_missing_columns(self):

        invalid = self.X.drop(columns=["clear_hz"])

        with self.assertRaises(ValueError):

            engineer_features(invalid)

    # Test 9: Invalid preprocessing configuration

    def test_invalid_configuration(self):

        with self.assertRaises(ValueError):

            build_preprocessor(feature_set="unknown")

        with self.assertRaises(ValueError):

            build_preprocessor(scaling="unknown")

    # Test 10: Training-only fitting and validation

    def test_all_fold_configurations(self):

        configurations = 0

        for fold in range(1, 6):

            X_train = self.X.loc[self.folds != fold]
            X_val = self.X.loc[self.folds == fold]

            for feature_set in FEATURE_SETS:

                real_train = select_features(
                    X_train,
                    feature_set
                )

                for method in SCALING_METHODS:

                    with self.subTest(
                        fold=fold,
                        features=feature_set,
                        scaling=method
                    ):

                        train, val, pipeline = preprocess_fold(
                            X_train,
                            X_val,
                            feature_set=feature_set,
                            scaling=method
                        )

                        self.assertTrue(
                            train.index.equals(X_train.index)
                        )

                        self.assertTrue(
                            val.index.equals(X_val.index)
                        )

                        self.assertTrue(
                            np.isfinite(train.to_numpy()).all()
                        )

                        self.assertTrue(
                            np.isfinite(val.to_numpy()).all()
                        )

                        scaler = pipeline.named_steps["scaling"]

                        if method == "standard":

                            np.testing.assert_allclose(
                                scaler.mean_,
                                real_train.mean().to_numpy()
                            )

                            np.testing.assert_allclose(
                                scaler.var_,
                                real_train.var(ddof=0).to_numpy()
                            )

                        elif method == "minmax":

                            np.testing.assert_allclose(
                                scaler.data_min_,
                                real_train.min().to_numpy()
                            )

                            np.testing.assert_allclose(
                                scaler.data_max_,
                                real_train.max().to_numpy()
                            )

                        elif method == "robust":

                            np.testing.assert_allclose(
                                scaler.center_,
                                real_train.median().to_numpy()
                            )

                        elif method == "none":

                            pd.testing.assert_frame_equal(
                                train,
                                real_train
                            )

                        pd.testing.assert_frame_equal(
                            pipeline.transform(X_val),
                            val
                        )

                        configurations += 1

        self.assertEqual(configurations, 100)

    # Test 11: Input immutability

    def test_input_immutability(self):

        X_before = self.X.copy(deep=True)

        for feature_set in FEATURE_SETS:

            select_features(
                self.X,
                feature_set
            )

        pd.testing.assert_frame_equal(
            self.X,
            X_before
        )

    # Test 12: Pipeline serialization

    def test_pipeline_serialization(self):

        X_train = self.X.loc[self.folds != 1]
        X_val = self.X.loc[self.folds == 1]

        _, expected, pipeline = preprocess_fold(
            X_train,
            X_val,
            feature_set="combined",
            scaling="standard"
        )

        serialized = pickle.dumps(pipeline)
        restored = pickle.loads(serialized)

        actual = restored.transform(X_val)

        pd.testing.assert_frame_equal(
            actual,
            expected
        )

    # Test 13: Relative color scale invariance

    def test_relative_color_invariance(self):

        original = select_features(
            self.X,
            "relative_rgb"
        )

        multiplied = select_features(
            self.X * 2,
            "relative_rgb"
        )

        np.testing.assert_allclose(
            original.to_numpy(),
            multiplied.to_numpy()
        )

    # Test 14: Integration with augmentation

    @unittest.skipUnless(
        find_spec("scripts.augmentation") is not None,
        "Augmentation module not merged yet."
    )
    def test_augmentation_integration(self):

        from scripts.augmentation import (
            apply_baseline,
            get_class_weights,
            apply_smote_with_provenance,
            apply_gaussian_noise_with_provenance
        )

        configurations = 0

        source_ids = (
            self.development["source_file"].astype(str)
            + ":"
            + self.development["source_row"].astype(str)
        )

        for fold in range(1, 6):

            train_mask = self.folds != fold
            val_mask = self.folds == fold

            X_train = self.X.loc[train_mask].copy()
            y_train = self.y.loc[train_mask].copy()

            X_val = self.X.loc[val_mask].copy()
            X_val_original = X_val.copy(deep=True)

            train_sources = source_ids.loc[train_mask]
            val_sources = source_ids.loc[val_mask]

            # Baseline
            X_base, y_base = apply_baseline(
                X_train,
                y_train
            )

            # Class weights
            weights = get_class_weights(y_train)

            self.assertEqual(
                set(weights),
                set(y_train.unique())
            )

            # SMOTE
            X_smote, y_smote, smote_provenance = (
                apply_smote_with_provenance(
                    X_train,
                    y_train,
                    train_sources,
                    fold=fold
                )
            )

            # Gaussian noise
            X_gaussian, y_gaussian, gaussian_provenance = (
                apply_gaussian_noise_with_provenance(
                    X_train,
                    y_train,
                    train_sources,
                    fold=fold
                )
            )

            # Verify synthetic sample sources
            for column in ["source_id_a", "source_id_b"]:

                self.assertTrue(
                    smote_provenance[column]
                    .isin(train_sources).all()
                )

                self.assertFalse(
                    smote_provenance[column]
                    .isin(val_sources).any()
                )

            self.assertTrue(
                gaussian_provenance["source_id"]
                .isin(train_sources).all()
            )

            self.assertFalse(
                gaussian_provenance["source_id"]
                .isin(val_sources).any()
            )

            strategies = {
                "baseline": (X_base, y_base),
                "class_weights": (X_base, y_base),
                "smote": (X_smote, y_smote),
                "gaussian": (X_gaussian, y_gaussian)
            }

            for strategy, (X_aug, y_aug) in strategies.items():

                self.assertEqual(len(X_aug), len(y_aug))

                for feature_set in FEATURE_SETS:

                    for method in SCALING_METHODS:

                        with self.subTest(
                            fold=fold,
                            strategy=strategy,
                            features=feature_set,
                            scaling=method
                        ):

                            train, val, pipeline = preprocess_fold(
                                X_aug,
                                X_val,
                                feature_set=feature_set,
                                scaling=method
                            )

                            self.assertEqual(
                                len(train), len(y_aug)
                            )

                            self.assertTrue(
                                train.index.equals(y_aug.index)
                            )

                            self.assertEqual(
                                len(val), len(X_val)
                            )

                            self.assertTrue(
                                val.index.equals(X_val.index)
                            )

                            self.assertTrue(
                                np.isfinite(train.to_numpy()).all()
                            )

                            self.assertTrue(
                                np.isfinite(val.to_numpy()).all()
                            )

                            # Independently verify preprocessing
                            # learned from augmented training only
                            expected_train = select_features(
                                X_aug,
                                feature_set
                            )

                            from scripts.preprocessing import (
                                create_scaler
                            )

                            expected_scaler = create_scaler(method)

                            if expected_scaler is not None:

                                expected_train = (
                                    expected_scaler.fit_transform(
                                        expected_train
                                    )
                                )

                            pd.testing.assert_frame_equal(
                                train,
                                expected_train
                            )

                            pd.testing.assert_frame_equal(
                                pipeline.transform(X_val),
                                val
                            )

                            configurations += 1

            pd.testing.assert_frame_equal(
                X_val,
                X_val_original
            )

            print(f"Fold {fold}: Augmentation integration passed.")

        self.assertEqual(configurations, 400)

        print(
            "\nVerified integrated configurations:",
            configurations
        )
if __name__ == "__main__":
    unittest.main()