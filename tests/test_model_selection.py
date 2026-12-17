"""Tests for fold-safe model selection."""

import os
import unittest
from pathlib import Path

import numpy as np

from scripts.model_selection import (
    MODELS,
    create_model,
    supports_strategy,
    evaluate_fold,
    evaluate_configuration
)


ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = Path(os.environ.get(
    "PAPER_DEVELOPMENT_ROOT",
    ROOT.parent / "paper-development-2026-12-16"
))


class TestModelFactory(unittest.TestCase):

    def test_all_models_created(self):

        for name in MODELS:

            with self.subTest(model=name):

                model = create_model(name)

                self.assertTrue(
                    hasattr(model, "fit")
                )

                self.assertTrue(
                    hasattr(model, "predict")
                )

    def test_fresh_model_instances(self):

        first = create_model("Random Forest")
        second = create_model("Random Forest")

        self.assertIsNot(first, second)

    def test_invalid_model(self):

        with self.assertRaises(ValueError):

            create_model("Unknown Model")

    def test_knn_class_weights_excluded(self):

        self.assertFalse(
            supports_strategy("KNN", "class_weights")
        )

    def test_dummy_baseline_only(self):

        self.assertTrue(
            supports_strategy("Dummy", "baseline")
        )

        self.assertFalse(
            supports_strategy("Dummy", "smote")
        )


class TestModelEvaluation(unittest.TestCase):

    def setUp(self):

        self.assertTrue(
            DATA_ROOT.is_dir(),
            "Verified development bundle is required."
        )

    def test_fold_sample_counts(self):

        result = evaluate_fold(
            model_name="Logistic Regression",
            fold=1,
            root=DATA_ROOT
        )

        metrics = result["metrics"]

        self.assertEqual(
            metrics["real_training_samples"], 357
        )

        self.assertEqual(
            metrics["validation_samples"], 94
        )

        self.assertEqual(
            metrics["synthetic_samples"], 0
        )

    def test_metrics_in_valid_range(self):

        result = evaluate_fold(
            model_name="Decision Tree",
            fold=1,
            root=DATA_ROOT
        )

        metrics = result["metrics"]

        for key in [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1"
        ]:

            self.assertGreaterEqual(metrics[key], 0)

            self.assertLessEqual(metrics[key], 1)

    def test_augmentation_preserves_validation(self):

        baseline = evaluate_fold(
            model_name="Decision Tree",
            fold=1,
            root=DATA_ROOT,
            strategy="baseline"
        )

        for strategy in ["smote", "gaussian"]:

            with self.subTest(strategy=strategy):

                augmented = evaluate_fold(
                    model_name="Decision Tree",
                    fold=1,
                    root=DATA_ROOT,
                    strategy=strategy
                )

                self.assertTrue(
                    baseline["y_true"].equals(
                        augmented["y_true"]
                    )
                )

                self.assertGreater(
                    augmented["metrics"]["synthetic_samples"],
                    0
                )

                self.assertEqual(
                    augmented["metrics"]["validation_samples"],
                    94
                )

    def test_five_fold_coverage(self):

        result = evaluate_configuration(
            model_name="Dummy",
            root=DATA_ROOT
        )

        metrics = result["fold_metrics"]

        self.assertEqual(len(metrics), 5)

        self.assertEqual(
            set(metrics["fold"]),
            {1, 2, 3, 4, 5}
        )

        self.assertEqual(
            metrics["validation_samples"].sum(),
            451
        )

        self.assertEqual(
            result["confusion_matrix"].sum(),
            451
        )

    def test_reproducibility(self):

        first = evaluate_fold(
            model_name="Decision Tree",
            fold=1,
            root=DATA_ROOT
        )

        second = evaluate_fold(
            model_name="Decision Tree",
            fold=1,
            root=DATA_ROOT
        )

        np.testing.assert_array_equal(
            first["y_pred"],
            second["y_pred"]
        )

    def test_class_weighted_gaussian_nb(self):

        result = evaluate_fold(
            model_name="Gaussian Naive Bayes",
            fold=1,
            root=DATA_ROOT,
            strategy="class_weights"
        )

        self.assertEqual(
            len(result["y_pred"]), 94
        )

        self.assertIsNotNone(
            result["class_weights"]
        )


    def test_weighted_gradient_boosting(self):

        result = evaluate_fold(
            model_name="Gradient Boosting",
            fold=1,
            root=DATA_ROOT,
            strategy="class_weights"
        )

        self.assertEqual(len(result["y_pred"]), 94)
        self.assertIsNotNone(result["class_weights"])
        self.assertEqual(
            result["metrics"]["synthetic_samples"], 0
        )

    def test_weighted_adaboost(self):

        result = evaluate_fold(
            model_name="AdaBoost",
            fold=1,
            root=DATA_ROOT,
            strategy="class_weights"
        )

        self.assertEqual(len(result["y_pred"]), 94)
        self.assertIsNotNone(result["class_weights"])
        self.assertEqual(
            result["metrics"]["synthetic_samples"], 0
        )


if __name__ == "__main__":
    unittest.main()