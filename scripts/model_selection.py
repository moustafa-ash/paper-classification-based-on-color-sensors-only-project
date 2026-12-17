
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier
)
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from scripts.augmentation import prepare_fold
from scripts.preprocessing import (
    preprocess_fold,
    FEATURE_SETS
)


# ============================================================
# Experiment Configuration
# ============================================================

RANDOM_STATE = 42

FOLDS = (1, 2, 3, 4, 5)

STRATEGIES = (
    "baseline",
    "class_weights",
    "smote",
    "gaussian"
)

MODELS = (
    "Dummy",
    "Logistic Regression",
    "KNN",
    "SVM",
    "Decision Tree",
    "Random Forest",
    "Gaussian Naive Bayes",
    "Gradient Boosting",
    "AdaBoost"
)


# ============================================================
# Model Factory
# ============================================================

def create_model(
    model_name,
    class_weights=None,
    random_state=RANDOM_STATE
):
    """Return an independent, unfitted classifier."""

    if model_name == "Dummy":
        return DummyClassifier(
            strategy="most_frequent"
        )

    if model_name == "Logistic Regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight=class_weights,
            random_state=random_state
        )

    if model_name == "KNN":
        return KNeighborsClassifier(
            n_neighbors=5
        )

    if model_name == "SVM":
        return SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight=class_weights,
            random_state=random_state
        )

    if model_name == "Decision Tree":
        return DecisionTreeClassifier(
            class_weight=class_weights,
            random_state=random_state
        )

    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=100,
            class_weight=class_weights,
            random_state=random_state,
            n_jobs=-1
        )

    if model_name == "Gaussian Naive Bayes":
        return GaussianNB()

    if model_name == "Gradient Boosting":
        return GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            random_state=random_state
        )

    if model_name == "AdaBoost":
        return AdaBoostClassifier(
            n_estimators=50,
            learning_rate=1.0,
            random_state=random_state
        )

    raise ValueError(
        f"Unknown model: {model_name}"
    )


# ============================================================
# Compatible Imbalance Strategies
# ============================================================

def supports_strategy(model_name, strategy):
    """Check whether a model supports an imbalance strategy."""

    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}")

    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")

    if model_name == "Dummy":
        return strategy == "baseline"

    if strategy == "class_weights" and model_name == "KNN":
        return False

    return True
# ============================================================
# Single-Fold Training and Evaluation
# ============================================================

def evaluate_fold(
    model_name,
    fold,
    root,
    feature_set="raw",
    strategy="baseline",
    scaling="standard",
    random_state=RANDOM_STATE
):
    """Train and evaluate a model on one frozen development fold."""

    if not supports_strategy(model_name, strategy):
        raise ValueError(
            f"{model_name} does not support {strategy}"
        )

    # 1. Prepare training and real validation data
    prepared = prepare_fold(
        fold,
        strategy,
        root=root,
        random_state=random_state
    )

    # 2. Apply feature engineering and preprocessing
    X_train, X_validation, pipeline = preprocess_fold(
        prepared.X_train,
        prepared.X_validation,
        feature_set=feature_set,
        scaling=scaling
    )

    y_train = prepared.y_train
    y_validation = prepared.y_validation

    # 3. Create a fresh classifier
    model = create_model(
        model_name,
        class_weights=prepared.class_weights,
        random_state=random_state
    )

    # 4. Train classifier
    if (
        model_name in (
            "Gaussian Naive Bayes",
            "Gradient Boosting",
            "AdaBoost"
        )
        and strategy == "class_weights"
    ):
        sample_weights = y_train.map(
            prepared.class_weights
        ).to_numpy()

        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weights
        )
    else:
        model.fit(X_train, y_train)

    # 5. Predict real validation samples
    y_pred = model.predict(X_validation)

    # 6. Calculate evaluation metrics
    labels = sorted(y_train.unique())

    metrics = {
        "model": model_name,
        "fold": fold,
        "feature_set": feature_set,
        "strategy": strategy,
        "scaling": scaling,
        "random_state": random_state,

        "accuracy": accuracy_score(
            y_validation, y_pred
        ),

        "macro_precision": precision_score(
            y_validation,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_validation,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_validation,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "real_training_samples": 451 - len(y_validation),
        "total_training_samples": len(y_train),

        "synthetic_samples": (
            len(y_train) - (451 - len(y_validation))
        ),

        "validation_samples": len(y_validation),
        "number_of_features": X_train.shape[1]
    }

    # 7. Per-class evaluation
    report = classification_report(
        y_validation,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    # 8. Confusion matrix
    matrix = confusion_matrix(
        y_validation,
        y_pred,
        labels=labels
    )

    return {
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix": matrix,
        "labels": labels,
        "y_true": y_validation,
        "y_pred": y_pred,
        "class_weights": prepared.class_weights,
        "provenance": prepared.provenance,
        "model_parameters": model.get_params()
    }
# ============================================================
# Five-Fold Cross-Validation
# ============================================================

def evaluate_configuration(
    model_name,
    root,
    feature_set="raw",
    strategy="baseline",
    scaling="standard",
    random_state=RANDOM_STATE
):
    """Evaluate one configuration across five frozen folds."""

    fold_results = []

    for fold in FOLDS:

        result = evaluate_fold(
            model_name=model_name,
            fold=fold,
            root=root,
            feature_set=feature_set,
            strategy=strategy,
            scaling=scaling,
            random_state=random_state
        )

        fold_results.append(result)

    fold_metrics = pd.DataFrame([
        result["metrics"]
        for result in fold_results
    ])

    summary = {
        "model": model_name,
        "feature_set": feature_set,
        "strategy": strategy,
        "scaling": scaling,
        "random_state": random_state,
        "folds": len(FOLDS),

        "mean_accuracy": fold_metrics["accuracy"].mean(),
        "std_accuracy": fold_metrics["accuracy"].std(),

        "mean_macro_precision": (
            fold_metrics["macro_precision"].mean()
        ),

        "mean_macro_recall": (
            fold_metrics["macro_recall"].mean()
        ),

        "mean_macro_f1": (
            fold_metrics["macro_f1"].mean()
        ),

        "std_macro_f1": (
            fold_metrics["macro_f1"].std()
        ),

        "mean_glossy_recall": np.mean([
            result["classification_report"]["glossy paper"]["recall"]
            for result in fold_results
        ])
    }

    # Collect out-of-fold predictions
    y_true = pd.concat([
        result["y_true"]
        for result in fold_results
    ])

    y_pred = np.concatenate([
        result["y_pred"]
        for result in fold_results
    ])

    if len(y_true) != 451 or not y_true.index.is_unique:
        raise ValueError(
            "Invalid out-of-fold validation coverage."
        )

    labels = sorted(y_true.unique())

    return {
        "summary": summary,
        "fold_metrics": fold_metrics,
        "fold_results": fold_results,

        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=labels
        ),

        "labels": labels
    }
# ============================================================
# Feature Set Comparison
# ============================================================

def compare_feature_sets(
    root,
    scaling="standard",
    strategy="baseline"
):
    """Compare classifiers across predefined feature sets."""

    results = []
    fold_records = []

    for model_name in MODELS:

        # Dummy classifier is independent of input features
        feature_sets = (
            ["raw"]
            if model_name == "Dummy"
            else list(FEATURE_SETS)
        )

        if not supports_strategy(model_name, strategy):
            continue

        for feature_set in feature_sets:

            print(
                f"Evaluating {model_name} | "
                f"{feature_set} | {strategy}",
                flush=True
            )

            result = evaluate_configuration(
                model_name=model_name,
                root=root,
                feature_set=feature_set,
                strategy=strategy,
                scaling=scaling
            )

            results.append(result["summary"])
            fold_records.append(result["fold_metrics"])

    summary = pd.DataFrame(results)

    summary = summary.sort_values(
        "mean_macro_f1",
        ascending=False
    ).reset_index(drop=True)

    fold_metrics = pd.concat(
        fold_records,
        ignore_index=True
    )

    return summary, fold_metrics
# ============================================================
# Candidate Shortlist for Hyperparameter Tuning
# ============================================================

SHORTLIST_CONFIGS = (
    ("Random Forest", "clear_normalized", "class_weights"),
    ("Random Forest", "combined", "class_weights"),
    ("Random Forest", "combined", "baseline"),
    ("Decision Tree", "clear_normalized", "smote"),
    ("KNN", "clear_normalized", "smote"),
    ("Gradient Boosting", "combined", "class_weights")
)


def create_shortlist(summary):
    """Select candidate configurations for the tuning stage."""

    selected = []

    for model_name, feature_set, strategy in SHORTLIST_CONFIGS:

        match = summary[
            (summary["model"] == model_name)
            & (summary["feature_set"] == feature_set)
            & (summary["strategy"] == strategy)
        ]

        if len(match) != 1:
            raise ValueError(
                "Missing or duplicate shortlist configuration"
            )

        selected.append(match.iloc[0])

    return pd.DataFrame(selected).sort_values(
        "mean_macro_f1",
        ascending=False
    ).reset_index(drop=True)