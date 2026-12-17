"""Jana Bassem's frozen-fold tuning, locked refit, and owner-only evaluation.

Run as a module from the repository root. Training requires an extracted
development-only bundle, not the full repository's data directory.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import subprocess
import time
from dataclasses import dataclass, asdict
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.pipeline import Pipeline

from scripts.augmentation import prepare_fold, _get_class_weights, _apply_smote
from scripts.development_data import (
    CHANNELS, DEVELOPMENT, MANIFEST, TEST, ROOT, load_development,
)
from scripts.model_selection import create_model, SHORTLIST_CONFIGS
from scripts.preprocessing import build_preprocessor, preprocess_fold

AUTHOR = "Jana Bassem"
DATASET_VERSION = "2026-12-16"
SEED = 42
FOLD_COUNTS = {1: 94, 2: 90, 3: 89, 4: 89, 5: 89}
LABELS = ["black matte paper", "cardboard", "colored craft paper",
          "glossy paper", "white printing paper"]
TUNING_DIR = Path("results/hyperparameter_tuning")
EVALUATION_DIR = Path("results/evaluation")
MODEL_PATH = Path("models/jana_selected_pipeline.joblib")
METADATA_PATH = Path("models/jana_selected_pipeline.json")
SHORTLIST_PATH = Path("results/model_selection/shortlisted_models.csv")

# Keep a fixed, modest budget per candidate. Each listed value is guaranteed
# representation, then additional combinations are sampled deterministically.
SEARCH_SPACES = {
    "Random Forest": {
        "n_estimators": (100, 200, 300),
        "max_depth": (None, 6, 12, 20),
        "min_samples_split": (2, 5, 10),
        "min_samples_leaf": (1, 2, 4),
        "max_features": ("sqrt", "log2", None),
    },
    "Decision Tree": {
        "max_depth": (None, 4, 8, 12, 20),
        "min_samples_split": (2, 5, 10),
        "min_samples_leaf": (1, 2, 4, 8),
        "criterion": ("gini", "entropy", "log_loss"),
    },
    "Gradient Boosting": {
        "n_estimators": (50, 100, 200),
        "learning_rate": (0.03, 0.05, 0.1, 0.2),
        "max_depth": (1, 2, 3, 4),
        "min_samples_leaf": (1, 2, 4),
        "subsample": (0.7, 0.85, 1.0),
    },
    "KNN": {
        "n_neighbors": (3, 5, 7, 9, 11, 15, 21),
        "weights": ("uniform", "distance"),
        "p": (1, 2),
    },
}
SEARCH_BUDGET = 24  # includes Farida's unmodified estimator as trial 0
LIMITATIONS = (
    "Development results are scan-level selection estimates, not independent "
    "performance estimates. Model and hyperparameter selection reuse the same "
    "five frozen folds; 250 legacy scans have unknown sheet identities. "
    "Independent evaluation across 11 sheets is a pilot under sampled lighting, "
    "distance, paper colors and finishes; correlated scans are not independent sheets."
)


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    model: str
    feature_set: str
    strategy: str
    scaling: str
    baseline_macro_f1: float
    baseline_accuracy: float


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported JSON value: {type(value)}")


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True,
                               default=json_default, allow_nan=False) + "\n")


def read_json(path: Path):
    return json.loads(path.read_text())


def git_head(repo: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo,
                                   text=True).strip()


def environment():
    packages = ["numpy", "pandas", "matplotlib", "scikit-learn",
                "imbalanced-learn", "ipykernel", "joblib"]
    return {"python": platform.python_version(), "platform": platform.platform(),
            "dependencies": {name: version(name) for name in packages}}


def load_bundle(root: Path):
    """Fail closed if a given training root contains actual held-out readings."""
    root = Path(root).resolve()
    forbidden = (TEST, Path("data/data_raw/paper_scans_test.csv"),
                 Path("data/audit/test_cleaning_audit_log.json"))
    if any((root / path).exists() for path in forbidden):
        raise ValueError("Use the extracted development-only bundle, not a full checkout.")
    development, manifest = load_development(root)
    if (len(development) != 451 or
            development.validation_fold.value_counts().to_dict() != FOLD_COUNTS or
            sorted(development["class"].unique()) != LABELS):
        raise ValueError("Unexpected frozen development counts or class labels")
    return development, manifest


def load_shortlist(repo=ROOT):
    """Read the actual committed shortlist; never rewrite it."""
    frame = pd.read_csv(Path(repo) / SHORTLIST_PATH)
    keys = list(frame[["model", "feature_set", "strategy"]].itertuples(index=False, name=None))
    if len(keys) != 6 or set(keys) != set(SHORTLIST_CONFIGS):
        raise ValueError("Shortlist differs from the six approved configurations.")
    if not frame["random_state"].eq(SEED).all() or not frame["folds"].eq(5).all():
        raise ValueError("Shortlist uses unexpected seed or validation structure.")
    return [Candidate(f"C{i:02d}", row.model, row.feature_set, row.strategy,
                      row.scaling, float(row.mean_macro_f1), float(row.mean_accuracy))
            for i, row in enumerate(frame.itertuples(index=False), 1)]


def trial_parameters(candidate: Candidate, budget=SEARCH_BUDGET):
    """Deterministic combination sampling; all dimensions have value coverage."""
    space = SEARCH_SPACES[candidate.model]
    baseline = create_model(candidate.model, random_state=SEED).get_params()
    baseline_values = {key: baseline[key] for key in space}
    keys = tuple(space)
    combos = list(itertools.product(*(space[k] for k in keys)))
    baseline_tuple = tuple(baseline_values[k] for k in keys)
    combos = [c for c in combos if c != baseline_tuple]
    rng = np.random.default_rng(SEED)
    shuffled = [combos[int(i)] for i in rng.permutation(len(combos))]
    selected = [baseline_tuple]
    # Greedy coverage before random completion; stable order breaks ties.
    uncovered = {(i, v) for i, k in enumerate(keys) for v in space[k]}
    uncovered -= {(i, v) for i, v in enumerate(baseline_tuple)}
    while uncovered and len(selected) < budget:
        best = max(shuffled, key=lambda c: sum((i, v) in uncovered for i, v in enumerate(c)))
        if not any((i, v) in uncovered for i, v in enumerate(best)):
            break
        selected.append(best)
        shuffled.remove(best)
        uncovered -= {(i, v) for i, v in enumerate(best)}
    if uncovered:
        raise ValueError("Search budget insufficient for parameter-value coverage.")
    selected.extend(shuffled[:max(0, budget - len(selected))])
    return [dict(zip(keys, values)) for values in selected]


def make_model(candidate, parameters, class_weights=None):
    """Instantiate a new baseline estimator with only declared tunable settings."""
    space = SEARCH_SPACES[candidate.model]
    for key, value in parameters.items():
        if key not in space or not any(type(value) is type(option) and value == option for option in space[key]):
            raise ValueError(f"Unsupported search parameter for {candidate.model}: {key}={value!r}")
    model = create_model(candidate.model, class_weights=class_weights, random_state=SEED)
    return model.set_params(**parameters)


def fit_classifier(model, candidate, X, y, weights):
    if candidate.strategy == "class_weights" and candidate.model == "Gradient Boosting":
        if weights is None:
            raise ValueError("Weighted Gradient Boosting requires training-only weights.")
        model.fit(X, y, sample_weight=y.map(weights).to_numpy())
    else:
        model.fit(X, y)
    return model


def metric_payload(y_true, predictions):
    report = classification_report(y_true, predictions, labels=LABELS,
                                   output_dict=True, zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_precision": float(precision_score(y_true, predictions, labels=LABELS,
                                                  average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, predictions, labels=LABELS,
                                            average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, predictions, labels=LABELS,
                                   average="macro", zero_division=0)),
        "glossy_recall": float(report["glossy paper"]["recall"]),
    }
    matrix = confusion_matrix(y_true, predictions, labels=LABELS)
    if matrix.sum() != len(y_true) or not all(0 <= v <= 1 for v in metrics.values()):
        raise ValueError("Evaluation produced invalid totals or metrics.")
    return metrics, report, matrix


def evaluate_fold(candidate, parameters, fold, bundle_root, development=None):
    """Refit augmentation, preprocessing, and a fresh classifier for each trial/fold."""
    if development is None:
        development, _ = load_bundle(bundle_root)
    started = time.perf_counter()
    prepared = prepare_fold(fold, candidate.strategy, root=Path(bundle_root), random_state=SEED)
    expected = development.loc[development.validation_fold.eq(fold)]
    training = development.loc[~development.validation_fold.eq(fold)]
    pd.testing.assert_frame_equal(prepared.X_validation, expected[CHANNELS])
    pd.testing.assert_series_equal(prepared.y_validation, expected["class"])
    if candidate.strategy == "class_weights":
        if prepared.class_weights != _get_class_weights(training["class"]):
            raise ValueError("Class weights are not derived from the training fold.")
    if prepared.provenance is not None:
        training_sources = set(training.source_file + ":" + training.source_row.astype(str))
        for col in ("source_id", "source_id_a", "source_id_b"):
            if col in prepared.provenance and not set(prepared.provenance[col]).issubset(training_sources):
                raise ValueError("Augmentation provenance includes a non-training source.")
        if len(prepared.provenance) != len(prepared.y_train) - len(training):
            raise ValueError("Augmentation count does not match its provenance.")
    X_train, X_val, preprocessor = preprocess_fold(
        prepared.X_train, prepared.X_validation, feature_set=candidate.feature_set,
        scaling=candidate.scaling)
    model = make_model(candidate, parameters, prepared.class_weights)
    fit_classifier(model, candidate, X_train, prepared.y_train, prepared.class_weights)
    predictions = model.predict(X_val)
    metrics, report, matrix = metric_payload(prepared.y_validation, predictions)
    metrics.update(fold=fold, real_training_samples=len(training),
                   total_training_samples=len(prepared.y_train), validation_samples=len(expected),
                   synthetic_samples=len(prepared.y_train) - len(training),
                   features=X_train.shape[1], elapsed_seconds=time.perf_counter()-started,
                   class_weights=json.dumps(prepared.class_weights, sort_keys=True))
    return {"metrics": metrics, "report": report, "matrix": matrix,
            "y_true": prepared.y_validation.copy(), "predictions": predictions,
            "preprocessor": preprocessor, "model": model}


def class_rows(report, **identifiers):
    return [{**identifiers, "class": label, **report[label]} for label in LABELS]


def matrix_rows(matrix, **identifiers):
    return [{**identifiers, "actual": actual, "predicted": predicted,
             "count": int(matrix[i, j])} for i, actual in enumerate(LABELS)
            for j, predicted in enumerate(LABELS)]


def summarize_folds(results):
    observed = pd.concat([r["y_true"] for r in results])
    predicted = np.concatenate([r["predictions"] for r in results])
    if len(observed) != 451 or not observed.index.is_unique:
        raise ValueError("Each real development scan must be validated exactly once.")
    frame = pd.DataFrame([r["metrics"] for r in results])
    if dict(zip(frame.fold, frame.validation_samples)) != FOLD_COUNTS:
        raise ValueError("Incomplete or mismatched frozen validation folds.")
    summary = {f"mean_{k}": float(frame[k].mean()) for k in
               ("accuracy", "macro_precision", "macro_recall", "macro_f1", "glossy_recall")}
    summary["std_macro_f1"] = float(frame.macro_f1.std(ddof=1))
    summary["std_accuracy"] = float(frame.accuracy.std(ddof=1))
    _, report, matrix = metric_payload(observed, predicted)
    return summary, report, matrix


def rank_frame(frame):
    """Macro F1 primary, then lower fold variability, higher glossy recall, stable ID."""
    return frame.sort_values(["mean_macro_f1", "std_macro_f1", "mean_glossy_recall",
                              "mean_accuracy", "candidate_id", "trial_id"],
                             ascending=[False, True, False, False, True, True]).reset_index(drop=True)


def source_hashes(repo):
    files = [SHORTLIST_PATH, Path("scripts/model_evaluation.py"),
             Path("scripts/model_selection.py"), Path("scripts/preprocessing.py"),
             Path("scripts/augmentation.py"), Path("scripts/development_data.py")]
    return {str(p): digest(repo/p) for p in files}


def run_tuning(bundle_root, repo=ROOT):
    repo, bundle_root = Path(repo).resolve(), Path(bundle_root).resolve()
    development, _ = load_bundle(bundle_root)
    out = repo/TUNING_DIR
    if (out/"tuning_run.json").exists() or (repo/MODEL_PATH).exists():
        raise FileExistsError("Existing tuning lock/model: use recorded results, not a new selection.")
    out.mkdir(parents=True, exist_ok=True)
    candidates = load_shortlist(repo)
    experiment_rows, fold_rows, per_class_rows, confusion_rows = [], [], [], []
    best_rows, best_reports, best_matrices, failed = [], [], [], []
    trial_plan = {}
    started = time.perf_counter()
    for candidate in candidates:
        print(f"Tuning {candidate.candidate_id}: {candidate.model} / {candidate.feature_set} / {candidate.strategy}", flush=True)
        trials = trial_parameters(candidate)
        trial_plan[candidate.candidate_id] = trials
        valid = []
        for n, params in enumerate(trials):
            trial_id = f"{candidate.candidate_id}-T{n:02d}"
            identifiers = {"candidate_id": candidate.candidate_id, "trial_id": trial_id}
            detail = {**asdict(candidate), **identifiers,
                      "parameters": json.dumps(params, sort_keys=True),
                      "baseline_trial": n == 0}
            fold_results = []
            for fold in FOLD_COUNTS:
                try:
                    result = evaluate_fold(candidate, params, fold, bundle_root, development)
                    fold_results.append(result)
                    fold_rows.append({**identifiers, **result["metrics"], "status": "ok", "error": ""})
                    per_class_rows.extend(class_rows(result["report"], **identifiers, fold=fold))
                    confusion_rows.extend(matrix_rows(result["matrix"], **identifiers, fold=fold))
                except Exception as exc:
                    failure = {**identifiers, "fold": fold, "status": "failed",
                               "error": f"{type(exc).__name__}: {exc}"}
                    failed.append(failure)
                    fold_rows.append(failure)
            if len(fold_results) != 5:
                experiment_rows.append({**detail, "status": "failed", "completed_folds": len(fold_results)})
                continue
            summary, report, matrix = summarize_folds(fold_results)
            row = {**detail, **summary, "status": "ok", "completed_folds": 5}
            experiment_rows.append(row)
            valid.append((row, report, matrix))
        if not valid or not any(row["baseline_trial"] for row, _, _ in valid):
            pd.DataFrame(experiment_rows).to_csv(out/"tuning_experiments.csv", index=False)
            pd.DataFrame(fold_rows).to_csv(out/"tuning_fold_metrics.csv", index=False)
            write_json(out/"failed_trials.json", failed)
            raise RuntimeError(f"{candidate.candidate_id}: missing valid baseline or trials; selection aborted.")
        ranked = rank_frame(pd.DataFrame([row for row, _, _ in valid]))
        winner_id = ranked.iloc[0].trial_id
        winner, report, matrix = next(item for item in valid if item[0]["trial_id"] == winner_id)
        baseline = next(row for row, _, _ in valid if row["baseline_trial"])
        winner = dict(winner)
        winner["reproduced_baseline_macro_f1"] = baseline["mean_macro_f1"]
        winner["baseline_reproduction_delta"] = baseline["mean_macro_f1"] - candidate.baseline_macro_f1
        winner["delta_vs_farida"] = winner["mean_macro_f1"] - candidate.baseline_macro_f1
        winner["delta_vs_reproduced"] = winner["mean_macro_f1"] - baseline["mean_macro_f1"]
        best_rows.append(winner)
        best_reports.extend(class_rows(report, candidate_id=candidate.candidate_id, trial_id=winner_id))
        best_matrices.extend(matrix_rows(matrix, candidate_id=candidate.candidate_id, trial_id=winner_id))
        print(f"  Best mean Macro F1: {winner['mean_macro_f1']:.4f}; baseline: {candidate.baseline_macro_f1:.4f}", flush=True)

    experiments = pd.DataFrame(experiment_rows)
    folds = pd.DataFrame(fold_rows)
    comparison = rank_frame(pd.DataFrame(best_rows))
    comparison.insert(0, "rank", np.arange(1, len(comparison)+1))
    winner = comparison.iloc[0].to_dict()
    selected = {k: winner[k] for k in ["candidate_id", "trial_id", "model", "feature_set",
                                      "strategy", "scaling", "mean_macro_f1", "std_macro_f1",
                                      "mean_accuracy", "mean_macro_precision", "mean_macro_recall",
                                      "mean_glossy_recall"]}
    selected.update(parameters=json.loads(winner["parameters"]), random_state=SEED,
                    selection_rule="Highest mean validation Macro F1; ties: lower sample SD, higher glossy recall, higher accuracy, stable trial ID.",
                    dataset_version=DATASET_VERSION, independent_test_samples_used=0,
                    development_sha256=digest(bundle_root/DEVELOPMENT),
                    manifest_sha256=digest(bundle_root/MANIFEST),
                    starting_git_commit=git_head(repo), limitations=LIMITATIONS,
                    selection_rationale=f"Rank 1 of six candidates by predefined validation rule; mean Macro F1 {winner['mean_macro_f1']:.6f}, SD {winner['std_macro_f1']:.6f}, glossy recall {winner['mean_glossy_recall']:.6f}.")
    experiments.to_csv(out/"tuning_experiments.csv", index=False)
    folds.to_csv(out/"tuning_fold_metrics.csv", index=False)
    comparison.to_csv(out/"baseline_vs_tuned.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(out/"tuning_fold_class_metrics.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(out/"tuning_fold_confusion_matrices.csv", index=False)
    pd.DataFrame(best_reports).to_csv(out/"tuned_oof_class_metrics.csv", index=False)
    pd.DataFrame(best_matrices).to_csv(out/"tuned_oof_confusion_matrices.csv", index=False)
    write_json(out/"best_hyperparameters.json",
               {r["candidate_id"]: json.loads(r["parameters"]) for r in best_rows})
    write_json(out/"selected_pipeline.json", selected)
    write_json(out/"failed_trials.json", failed)
    create_tuning_figures(repo)
    write_json(out/"tuning_run.json", {
        "author": AUTHOR, "dataset_version": DATASET_VERSION, "development_samples": 451,
        "independent_test_samples_used": 0, "frozen_fold_counts": FOLD_COUNTS,
        "random_state": SEED, "search_budget_per_candidate": SEARCH_BUDGET,
        "search_spaces": SEARCH_SPACES, "trial_plan": trial_plan,
        "attempted_trials": len(experiments), "successful_trials": int(experiments.status.eq("ok").sum()),
        "attempted_fold_fits": len(folds), "failed_fold_fits": len(failed),
        "elapsed_seconds": time.perf_counter()-started,
        "starting_git_commit": git_head(repo), "source_sha256": source_hashes(repo),
        "development_sha256": selected["development_sha256"],
        "manifest_sha256": selected["manifest_sha256"],
        "selected_pipeline_sha256": digest(out/"selected_pipeline.json"),
        "environment": environment(), "limitations": LIMITATIONS,
    })
    return comparison


def candidate_from_selection(selected):
    return Candidate(selected["candidate_id"], selected["model"], selected["feature_set"],
                     selected["strategy"], selected["scaling"], 0.0, 0.0)


def prepare_full_training(development, candidate):
    X, y = development[CHANNELS].copy(), development["class"].copy()
    weights, provenance = None, None
    if candidate.strategy == "class_weights":
        weights = _get_class_weights(y)
    elif candidate.strategy == "smote":
        sources = development.source_file + ":" + development.source_row.astype(str)
        # Fold 0 is a provenance tag for the all-development refit, not a validation fold.
        X, y, provenance = _apply_smote(X, y, sources, 0, random_state=SEED)
        if len(provenance) != len(y) - 451:
            raise ValueError("Invalid full-development augmentation provenance.")
        for col in ("source_id_a", "source_id_b"):
            if not set(provenance[col]).issubset(set(sources)):
                raise ValueError("Unexpected source in full-development augmentation.")
    elif candidate.strategy != "baseline":
        raise ValueError("Unknown selected strategy.")
    return X, y, weights, provenance


def refit_selected(bundle_root, repo=ROOT):
    repo, bundle_root = Path(repo).resolve(), Path(bundle_root).resolve()
    if (repo/MODEL_PATH).exists() or (repo/METADATA_PATH).exists():
        raise FileExistsError("Locked model already exists; do not retrain after selection.")
    tuning = repo/TUNING_DIR
    run, selected = read_json(tuning/"tuning_run.json"), read_json(tuning/"selected_pipeline.json")
    if digest(tuning/"selected_pipeline.json") != run["selected_pipeline_sha256"]:
        raise ValueError("Selection record has changed after tuning.")
    if source_hashes(repo) != run["source_sha256"]:
        raise ValueError("Experiment source files differ from the locked tuning run.")
    if environment()["dependencies"] != run["environment"]["dependencies"]:
        raise ValueError("Refit dependencies differ from the locked tuning run.")
    development, _ = load_bundle(bundle_root)
    if (digest(bundle_root/DEVELOPMENT) != selected["development_sha256"] or
            digest(bundle_root/MANIFEST) != selected["manifest_sha256"]):
        raise ValueError("Full refit requires the same verified development release.")
    candidate = candidate_from_selection(selected)
    X, y, weights, provenance = prepare_full_training(development, candidate)
    preprocessor = build_preprocessor(candidate.feature_set, candidate.scaling)
    transformed = preprocessor.fit_transform(X)
    classifier = fit_classifier(make_model(candidate, selected["parameters"], weights),
                                candidate, transformed, y, weights)
    model = Pipeline([("preprocessing", preprocessor), ("classifier", classifier)])
    model_path = repo/MODEL_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)
    sample = development[CHANNELS].iloc[:5]
    expected = model.predict(sample)
    joblib.dump(model, model_path, compress=3)
    restored = joblib.load(model_path)
    actual = restored.predict(sample)
    if not np.array_equal(expected, actual) or not set(actual).issubset(LABELS):
        raise RuntimeError("Serialized inference pipeline is not reproducible.")
    if provenance is not None:
        provenance.to_csv(tuning/"final_refit_augmentation_provenance.csv", index=False)
    meta = {"author": AUTHOR, "dataset_version": DATASET_VERSION,
            "selected_pipeline_sha256": digest(tuning/"selected_pipeline.json"),
            "model_sha256": digest(model_path), "selected_configuration": selected,
            "actual_classifier_parameters": classifier.get_params(),
            "inference_channels": CHANNELS, "classes": LABELS,
            "real_training_samples": 451, "synthetic_training_samples": len(y)-451,
            "total_training_samples": len(y), "class_weights": weights,
            "serialization_verified": True, "independent_test_samples_used": 0,
            "environment": environment(), "source_sha256": source_hashes(repo)}
    write_json(repo/METADATA_PATH, meta)
    return meta


def load_locked_model(repo=ROOT):
    repo = Path(repo).resolve()
    meta = read_json(repo/METADATA_PATH)
    locked = repo/TUNING_DIR/"selected_pipeline.json"
    if digest(locked) != meta["selected_pipeline_sha256"] or digest(repo/MODEL_PATH) != meta["model_sha256"]:
        raise ValueError("Locked model or selection hash mismatch.")
    if meta["selected_configuration"] != read_json(locked):
        raise ValueError("Model metadata disagrees with the locked selection.")
    return joblib.load(repo/MODEL_PATH), meta


def evaluate_independent(owner_root, approval_file, repo=ROOT):
    """Owner-only one-shot evaluation. A separate approval record is mandatory."""
    repo, owner_root = Path(repo).resolve(), Path(owner_root).resolve()
    model, meta = load_locked_model(repo)
    approval = read_json(Path(approval_file))
    if (approval.get("authorized_by") != "Moustafa Mohamed" or
            approval.get("approved") is not True or
            not str(approval.get("evaluation_owner", "")).strip() or
            approval.get("model_sha256") != meta["model_sha256"] or
            approval.get("selected_pipeline_sha256") != meta["selected_pipeline_sha256"] or
            not str(approval.get("approval_reference", "")).strip()):
        raise PermissionError("Explicit project-lead approval for this exact locked artifact is required.")
    out = repo/EVALUATION_DIR
    out.mkdir(parents=True, exist_ok=True)
    # Exclusive marker before any held-out sensor values are accessed.
    # A failed attempt remains recorded and requires owner review, not a rerun.
    with (out/"independent_evaluation_started.json").open("x") as stream:
        json.dump({"approval": approval, "model_sha256": meta["model_sha256"]}, stream, indent=2)
    from scripts.development_data import load_final_test, verified_bytes, read_csv, validate_manifest, MANIFEST_COLUMNS
    manifest = read_csv(verified_bytes(owner_root, MANIFEST), MANIFEST_COLUMNS)
    validate_manifest(manifest)
    if digest(owner_root/MANIFEST) != meta["selected_configuration"]["manifest_sha256"]:
        raise ValueError("Owner manifest differs from the locked development manifest.")
    test = load_final_test(owner_root, manifest)
    if len(test) != 80 or test.sheet_id.nunique() != 11 or sorted(test["class"].unique()) != LABELS:
        raise ValueError("Unexpected independent evaluation partition.")
    prediction = model.predict(test[CHANNELS])
    metrics, report, matrix = metric_payload(test["class"], prediction)
    result = {"dataset_version": DATASET_VERSION, "independent_test_samples": 80,
              "independent_test_sheets": 11, **metrics, "model_sha256": meta["model_sha256"],
              "development_validation": {k: v for k, v in meta["selected_configuration"].items()
                                         if k.startswith("mean_") or k.startswith("std_")},
              "limitations": LIMITATIONS}
    write_json(out/"final_test_metrics.json", result)
    pd.DataFrame(class_rows(report)).to_csv(out/"final_classification_report.csv", index=False)
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).rename_axis("actual").to_csv(out/"final_confusion_matrix.csv")
    by_sheet = test[["sheet_id", "class"]].copy()
    by_sheet["correct"] = prediction == test["class"].to_numpy()
    sheets = by_sheet.groupby(["sheet_id", "class"], as_index=False).agg(
        scans=("correct", "size"), correct_scans=("correct", "sum"), scan_accuracy=("correct", "mean"))
    sheets.to_csv(out/"sheet_level_results.csv", index=False)
    result["mean_sheet_accuracy"] = float(sheets.scan_accuracy.mean())
    write_json(out/"final_test_metrics.json", result)
    create_evaluation_figures(repo)
    write_json(out/"evaluation_run.json", {"author": AUTHOR, "approval": approval,
        "model_sha256": meta["model_sha256"], "selected_pipeline_sha256": meta["selected_pipeline_sha256"],
        "dataset_version": DATASET_VERSION, "test_sha256": digest(owner_root/TEST),
        "test_samples": 80, "test_sheets": 11, "environment": environment(),
        "source_sha256": source_hashes(repo), "limitations": LIMITATIONS})
    return result


def save_figure(fig, repo, name):
    folder = Path(repo)/"images/figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder/f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(folder/f"{name}.pdf", bbox_inches="tight")


def create_tuning_figures(repo=ROOT):
    import matplotlib.pyplot as plt
    repo = Path(repo)
    out = repo/TUNING_DIR
    comparison = pd.read_csv(out/"baseline_vs_tuned.csv")
    experiments = pd.read_csv(out/"tuning_experiments.csv")
    folds = pd.read_csv(out/"tuning_fold_metrics.csv")
    reports = pd.read_csv(out/"tuned_oof_class_metrics.csv")
    names = [f"{r.candidate_id} {r.model}\n{r.feature_set} / {r.strategy}" for r in comparison.itertuples()]
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
        y = np.arange(len(names))
        ax.barh(y-.18, comparison.baseline_macro_f1, .35, label="Farida baseline", color="#A7B6C4")
        ax.barh(y+.18, comparison.mean_macro_f1, .35, label="Tuned", color="#156B89")
        ax.set(yticks=y, yticklabels=names, xlim=(0, 1), xlabel="Mean validation Macro F1", title="Baseline versus tuned candidates")
        ax.invert_yaxis(); ax.legend(loc="lower right")
        save_figure(fig, repo, "07_baseline_vs_tuned"); plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
        for i, row in enumerate(comparison.itertuples()):
            values = experiments.loc[(experiments.candidate_id == row.candidate_id) & (experiments.status == "ok"), "mean_macro_f1"]
            jitter = np.linspace(-.13, .13, len(values))
            ax.scatter(np.full(len(values), i)+jitter, values, color="#7DA4B5", alpha=.7, s=20)
            ax.scatter(i, row.mean_macro_f1, marker="D", color="#C15B27", s=46)
        ax.set(xticks=range(len(names)), xticklabels=comparison.candidate_id, ylabel="Mean validation Macro F1",
               title="Hyperparameter search: successful trials (diamond = selected trial)", ylim=(0,1))
        save_figure(fig, repo, "07_hyperparameter_search"); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.8, 4.8), layout="constrained")
        for row in comparison.itertuples():
            points = folds.loc[(folds.trial_id == row.trial_id) & (folds.status == "ok")].sort_values("fold")
            ax.plot(points.fold, points.macro_f1, marker="o", label=row.candidate_id)
        ax.set(xticks=list(FOLD_COUNTS), ylim=(0,1), xlabel="Frozen validation fold", ylabel="Macro F1",
               title="Fold-to-fold consistency of tuned candidates")
        ax.legend(ncols=3)
        save_figure(fig, repo, "07_validation_fold_consistency"); plt.close(fig)

        selected = reports.loc[reports.candidate_id.eq(comparison.iloc[0].candidate_id)]
        fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
        x = np.arange(len(selected))
        for k, (metric, color) in enumerate([("precision","#7DA4B5"),("recall","#156B89"),("f1-score","#C15B27")]):
            ax.bar(x+(k-1)*.24, selected[metric], .23, label=metric, color=color)
        ax.set(xticks=x, xticklabels=[label.replace(" paper","\npaper") for label in selected["class"]],
               ylim=(0,1), ylabel="Score", title="Selected pipeline: pooled real out-of-fold class metrics")
        ax.legend()
        save_figure(fig, repo, "07_selected_per_class_metrics"); plt.close(fig)


def create_evaluation_figures(repo=ROOT):
    import matplotlib.pyplot as plt
    repo = Path(repo); out = repo/EVALUATION_DIR
    result = read_json(out/"final_test_metrics.json")
    matrix = pd.read_csv(out/"final_confusion_matrix.csv", index_col=0).to_numpy()
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues")
    for i, j in itertools.product(range(5), repeat=2):
        ax.text(j, i, str(matrix[i,j]), ha="center", va="center",
                color="white" if matrix[i,j] > matrix.max()/2 else "black")
    ax.set(xticks=range(5), yticks=range(5), xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Predicted class", ylabel="Actual class", title="Independent test confusion matrix (80 scans)")
    ax.tick_params(axis="x", rotation=30); fig.colorbar(image, ax=ax)
    save_figure(fig, repo, "08_independent_confusion_matrix"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    metrics = ["accuracy", "macro_f1", "macro_precision", "macro_recall"]
    x = np.arange(len(metrics))
    ax.bar(x-.18, [result["development_validation"]["mean_"+m] for m in metrics], .35, label="Development fold mean")
    ax.bar(x+.18, [result[m] for m in metrics], .35, label="Independent test")
    ax.set(xticks=x, xticklabels=["Accuracy","Macro F1","Macro precision","Macro recall"],
           ylim=(0,1), ylabel="Score", title="Development selection estimates versus independent evaluation")
    ax.legend()
    save_figure(fig, repo, "08_development_vs_independent"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("tune", "refit"):
        command = commands.add_parser(name)
        command.add_argument("--development-root", required=True, type=Path)
    evaluation = commands.add_parser("evaluate-owner")
    evaluation.add_argument("--owner-root", required=True, type=Path)
    evaluation.add_argument("--approval-file", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "tune":
        print(run_tuning(args.development_root).to_string(index=False))
    elif args.command == "refit":
        print(json.dumps(refit_selected(args.development_root), indent=2, default=json_default))
    else:
        print(json.dumps(evaluate_independent(args.owner_root, args.approval_file), indent=2))


if __name__ == "__main__":
    main()
