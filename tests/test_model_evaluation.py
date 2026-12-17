"""Tests for Jana's tuning and locked refit. No independent readings are used."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from scripts.augmentation import prepare_fold, _get_class_weights
from scripts.development_data import CHANNELS, MANIFEST, ROOT, TEST, FROZEN_SHA256
from scripts.model_evaluation import (
    FOLD_COUNTS, LABELS, SEARCH_SPACES, Candidate, evaluate_fold, load_bundle,
    load_shortlist, make_model, metric_payload, prepare_full_training, rank_frame,
    trial_parameters, summarize_folds, fit_classifier, evaluate_independent,
    evaluation_directory, verify_model_lock, ATTEMPT, RUN,
)
from scripts.preprocessing import build_preprocessor, select_features

DATA_ROOT = Path(os.environ.get("PAPER_DEVELOPMENT_ROOT",
                               ROOT.parent / "paper-development-2026-12-16"))


class TestTuningContract(unittest.TestCase):
    def setUp(self):
        self.candidates = load_shortlist(ROOT)

    def test_actual_six_candidates(self):
        self.assertEqual(len(self.candidates), 6)
        self.assertEqual(len({(c.model, c.feature_set, c.strategy) for c in self.candidates}), 6)

    def test_search_is_deterministic_and_covers_all_values(self):
        for candidate in self.candidates:
            with self.subTest(candidate=candidate.candidate_id):
                trials = trial_parameters(candidate)
                self.assertEqual(trials, trial_parameters(candidate))
                self.assertLessEqual(len(trials), 24)
                self.assertEqual(len(trials), len({json.dumps(x, sort_keys=True) for x in trials}))
                for key, options in SEARCH_SPACES[candidate.model].items():
                    self.assertEqual({t[key] for t in trials}, set(options))

    def test_fresh_estimator_and_params(self):
        for candidate in self.candidates:
            params = trial_parameters(candidate)[-1]
            first, second = make_model(candidate, params), make_model(candidate, params)
            self.assertIsNot(first, second)
            for key, value in params.items():
                self.assertEqual(first.get_params()[key], value)

    def test_invalid_params(self):
        candidate = self.candidates[0]
        for params in ({"unknown_parameter": 2}, {"n_estimators": -1}, {"max_depth": -3}, {"min_samples_leaf": True}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                make_model(candidate, params)

    def test_metrics_and_matrix(self):
        metrics, report, matrix = metric_payload(LABELS, LABELS)
        self.assertTrue(all(v == 1 for v in metrics.values()))
        self.assertEqual(int(matrix.sum()), 5)
        self.assertEqual(int(np.trace(matrix)), 5)
        self.assertEqual(report["glossy paper"]["support"], 1)

    def test_rank_primary_then_consistency_then_recall(self):
        frame = pd.DataFrame([
            {"candidate_id":"C02","trial_id":"T02","mean_macro_f1":.8,
             "std_macro_f1":.1,"mean_glossy_recall":.9,"mean_accuracy":.9},
            {"candidate_id":"C01","trial_id":"T01","mean_macro_f1":.8,
             "std_macro_f1":.05,"mean_glossy_recall":.6,"mean_accuracy":.8},
            {"candidate_id":"C03","trial_id":"T03","mean_macro_f1":.81,
             "std_macro_f1":.2,"mean_glossy_recall":.4,"mean_accuracy":.7},
        ])
        self.assertEqual(rank_frame(frame).candidate_id.tolist(), ["C03","C01","C02"])

    def test_full_checkout_refused_without_reading_test(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/TEST
            path.parent.mkdir(parents=True)
            path.touch()
            with self.assertRaisesRegex(ValueError, "development-only"):
                load_bundle(root)

class TestCommittedLock(unittest.TestCase):
    def test_release_bytes_verify_without_loading(self):
        with patch("scripts.model_evaluation.joblib.load") as loader:
            _, metadata = verify_model_lock(ROOT)
        self.assertEqual(metadata["real_training_samples"], 451)
        loader.assert_not_called()

    def test_inference_source_and_dependency_drift_rejected(self):
        with patch("scripts.model_evaluation.source_hashes", return_value={
            "scripts/preprocessing.py": "changed",
        }), self.assertRaisesRegex(ValueError, "inference source mismatch"):
            verify_model_lock(ROOT)
        with patch("scripts.model_evaluation.version", return_value="0"), self.assertRaisesRegex(
            ValueError, "dependency mismatch"
        ):
            verify_model_lock(ROOT)


class TestOwnerEvaluation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root/"code"
        self.owner = self.root/"owner"
        self.out = evaluation_directory(self.owner)
        self.approval_file = self.root/"approval.json"
        self.approval = dict(approved=True, authorized_by="Moustafa Mohamed",
                             evaluation_owner="Synthetic custodian", approval_reference="Synthetic reference",
                             code_commit="commit", model_sha256="model", selected_pipeline_sha256="selection",
                             private_note="Do not copy this")
        self.meta = dict(model_sha256="model", selected_pipeline_sha256="selection",
                         selected_configuration={"manifest_sha256": FROZEN_SHA256[MANIFEST]})
        self.replace("git_head", return_value="commit")
        self.replace("subprocess.run", return_value=Mock(returncode=0))
        self.lock = self.replace("verify_model_lock", return_value=(b"fake model", self.meta))
        self.manifest = self.replace("verified_bytes", return_value=b"synthetic manifest")
        self.replace("read_csv")
        self.replace("validate_manifest")
        self.replace("hashlib.sha256", return_value=Mock(hexdigest=Mock(return_value=FROZEN_SHA256[MANIFEST])))
        self.replace("source_hashes", return_value={})
        self.replace("environment", return_value={})
        self.replace("create_evaluation_figures")
        # The loader is mocked and the only file named TEST is an empty temporary fixture.
        (self.owner/TEST).parent.mkdir(parents=True)
        (self.owner/TEST).touch()
        sheets = np.r_[np.arange(11), np.arange(69) % 11]
        labels = [LABELS[i % 5] for i in sheets]
        frame = pd.DataFrame({"sheet_id": sheets, "class": labels, **{c: 100. for c in CHANNELS}})
        self.test_data = self.replace("load_final_test", return_value=frame)
        self.loader = self.replace("joblib.load", return_value=Mock(predict=Mock(return_value=labels)))

    def replace(self, name, **kwargs):
        patcher = patch("scripts.model_evaluation."+name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def evaluate(self, repo=None):
        self.approval_file.write_text(json.dumps(self.approval), encoding="utf-8")
        return evaluate_independent(self.owner, self.approval_file, repo=repo or self.repo)

    def test_invalid_approval_never_loads_model(self):
        for field, bad in (("approved", False), ("evaluation_owner", None),
                           ("approval_reference", []), ("code_commit", "wrong"),
                           ("model_sha256", "wrong"), ("selected_pipeline_sha256", "wrong")):
            with self.subTest(field=field):
                with patch.dict(self.approval, {field: bad}), self.assertRaises(PermissionError):
                    self.evaluate()
        self.loader.assert_not_called()
        self.test_data.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_preflight_failure_leaves_no_attempt(self):
        self.manifest.side_effect = ValueError("Invalid manifest")
        with self.assertRaisesRegex(ValueError, "Invalid manifest"):
            self.evaluate()
        self.loader.assert_not_called()
        self.test_data.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_synthetic_run_is_shared_across_checkouts(self):
        self.assertEqual(self.evaluate()["accuracy"], 1.)
        run = json.loads((self.out/RUN).read_text())
        self.assertEqual(run["code_commit"], self.approval["code_commit"])
        self.assertNotIn("private_note", run)
        matrix = pd.read_csv(self.out/"final_confusion_matrix.csv", index_col=0)
        self.assertEqual(matrix.to_numpy().sum(), 80)
        sheets = pd.read_csv(self.out/"sheet_level_results.csv")
        self.assertEqual(len(sheets), 11)
        self.assertEqual(sheets.scans.sum(), 80)
        with self.assertRaises(FileExistsError):
            self.evaluate(self.root/"second-code")
        self.test_data.assert_called_once()

    def test_failure_after_start_prevents_retry(self):
        self.test_data.side_effect = OSError("Interrupted")
        with self.assertRaisesRegex(OSError, "Interrupted"):
            self.evaluate()
        self.assertTrue((self.out/ATTEMPT).is_file())
        self.assertFalse((self.out/RUN).exists())
        with self.assertRaises(FileExistsError):
            self.evaluate(self.root/"second-code")
        self.test_data.assert_called_once()


@unittest.skipUnless(DATA_ROOT.is_dir(), "Provide the approved development-only bundle")
class TestFrozenDevelopment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.manifest = load_bundle(DATA_ROOT)
        cls.candidates = load_shortlist(ROOT)

    def test_verified_development_counts(self):
        self.assertEqual(len(self.data), 451)
        self.assertEqual(self.data.validation_fold.value_counts().to_dict(), FOLD_COUNTS)
        known = self.data.loc[self.data.sheet_id.ne("")]
        self.assertTrue(known.groupby("sheet_id").validation_fold.nunique().eq(1).all())

    def test_each_validation_scan_once(self):
        indexes = []
        for fold, count in FOLD_COUNTS.items():
            prepared = prepare_fold(fold, "baseline", root=DATA_ROOT)
            expected = self.data.loc[self.data.validation_fold.eq(fold)]
            self.assertEqual(len(prepared.y_validation), count)
            pd.testing.assert_frame_equal(prepared.X_validation, expected[CHANNELS])
            indexes.extend(prepared.y_validation.index.tolist())
        self.assertEqual(len(indexes), len(set(indexes)))
        self.assertEqual(set(indexes), set(self.data.index))

    def test_training_only_class_weights_and_scaling(self):
        candidate = self.candidates[0]
        params = trial_parameters(candidate)[0]
        trained = evaluate_fold(candidate, params, 1, DATA_ROOT, self.data)
        expected_training = self.data.loc[self.data.validation_fold.ne(1)]
        weights = _get_class_weights(expected_training["class"])
        self.assertEqual(trained["model"].class_weight, weights)
        np.testing.assert_allclose(trained["preprocessor"].named_steps["scaling"].mean_,
                                   select_features(expected_training[CHANNELS], candidate.feature_set).mean().to_numpy())

    def test_smote_real_validation_and_provenance(self):
        candidate = next(c for c in self.candidates if c.model == "KNN")
        result = evaluate_fold(candidate, trial_parameters(candidate)[0], 1, DATA_ROOT, self.data)
        self.assertEqual(result["metrics"]["validation_samples"], 94)
        self.assertGreater(result["metrics"]["synthetic_samples"], 0)
        pd.testing.assert_series_equal(result["y_true"], self.data.loc[self.data.validation_fold.eq(1), "class"])
        self.assertEqual(int(result["matrix"].sum()), 94)

    def test_weighted_gradient_boosting(self):
        candidate = next(c for c in self.candidates if c.model == "Gradient Boosting")
        result = evaluate_fold(candidate, trial_parameters(candidate)[0], 1, DATA_ROOT, self.data)
        self.assertEqual(result["metrics"]["validation_samples"], 94)
        self.assertTrue(json.loads(result["metrics"]["class_weights"]))
        self.assertGreaterEqual(result["metrics"]["macro_f1"], 0)
        self.assertLessEqual(result["metrics"]["macro_f1"], 1)

    def test_reproducibility(self):
        candidate = next(c for c in self.candidates if c.model == "KNN")
        params = trial_parameters(candidate)[0]
        first = evaluate_fold(candidate, params, 2, DATA_ROOT, self.data)
        second = evaluate_fold(candidate, params, 2, DATA_ROOT, self.data)
        np.testing.assert_array_equal(first["predictions"], second["predictions"])
        self.assertIsNot(first["model"], second["model"])
        self.assertEqual(first["metrics"]["macro_f1"], second["metrics"]["macro_f1"])

    def test_fold_aggregation(self):
        candidate = next(c for c in self.candidates if c.model == "KNN")
        results = [evaluate_fold(candidate, trial_parameters(candidate)[0], f, DATA_ROOT, self.data)
                   for f in FOLD_COUNTS]
        summary, _, matrix = summarize_folds(results)
        self.assertEqual(matrix.sum(), 451)
        self.assertTrue(0 <= summary["mean_macro_f1"] <= 1)
        with self.assertRaises(ValueError):
            summarize_folds(results[:-1]+[results[0]])

    def test_full_development_refit_and_serialization(self):
        for candidate in self.candidates:
            with self.subTest(candidate=candidate.candidate_id):
                X, y, weights, provenance = prepare_full_training(self.data, candidate)
                self.assertGreaterEqual(len(y), 451)
                if candidate.strategy == "smote":
                    self.assertEqual(len(provenance), len(y)-451)
                    self.assertTrue(y.value_counts().nunique() == 1)
                else:
                    self.assertEqual(len(y), 451)
                preprocessor = build_preprocessor(candidate.feature_set, candidate.scaling)
                clf = fit_classifier(make_model(candidate, trial_parameters(candidate)[0], weights),
                                     candidate, preprocessor.fit_transform(X), y, weights)
                pipeline = Pipeline([("preprocessing",preprocessor),("classifier",clf)])
                raw = self.data[CHANNELS].iloc[:8]
                expected = pipeline.predict(raw)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/"pipeline.joblib"
                    joblib.dump(pipeline, path)
                    observed = joblib.load(path).predict(raw)
                np.testing.assert_array_equal(expected, observed)
                self.assertTrue(set(observed).issubset(LABELS))


if __name__ == "__main__":
    unittest.main()
