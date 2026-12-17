"""Sensor feature engineering and fold-safe preprocessing."""

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)

from scripts.development_data import CHANNELS


# ============================================================
# Configuration
# ============================================================

FEATURE_SETS = {
    "raw": [
        "red_hz",
        "green_hz",
        "blue_hz",
        "clear_hz"
    ],

    "intensity_only": [
        "clear_hz"
    ],

    "relative_rgb": [
        "red_proportion",
        "green_proportion"
    ],

    "clear_normalized": [
        "red_clear_ratio",
        "green_clear_ratio",
        "blue_clear_ratio"
    ],

    "combined": [
        "clear_hz",
        "red_proportion",
        "green_proportion"
    ]
}

SCALING_METHODS = (
    "none",
    "standard",
    "minmax",
    "robust"
)


# ============================================================
# Feature Engineering
# ============================================================

def engineer_features(X_raw):
    """Calculate features using original sensor channels only."""

    if not isinstance(X_raw, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if not X_raw.columns.is_unique:
        raise ValueError("Input contains duplicate column names.")

    missing = set(CHANNELS) - set(X_raw.columns)

    if missing:
        raise ValueError(
            f"Missing sensor channels: {sorted(missing)}"
        )

    features = X_raw[CHANNELS].astype(float).copy()

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Nonfinite sensor readings detected.")

    if not (features > 0).all().all():
        raise ValueError("Sensor frequencies must be positive.")

    R = features["red_hz"]
    G = features["green_hz"]
    B = features["blue_hz"]
    C = features["clear_hz"]

    rgb_sum = R + G + B

    # Relative RGB proportions
    features["red_proportion"] = R / rgb_sum
    features["green_proportion"] = G / rgb_sum
    features["blue_proportion"] = B / rgb_sum

    # Clear-normalized features
    features["red_clear_ratio"] = R / C
    features["green_clear_ratio"] = G / C
    features["blue_clear_ratio"] = B / C

    # Descriptive measurement consistency indicator
    features["rgb_sum_clear_ratio"] = rgb_sum / C

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Nonfinite derived features detected.")

    return features


# ============================================================
# Feature Set Selection
# ============================================================

def select_features(X_raw, feature_set="raw"):
    """Generate and select a predefined sensor feature set."""

    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"Unknown feature set: {feature_set}"
        )

    features = engineer_features(X_raw)

    return features[FEATURE_SETS[feature_set]].copy()


# ============================================================
# Scaling
# ============================================================

def create_scaler(method="standard"):
    """Return an independent, unfitted scaler."""

    scalers = {
        "none": None,
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler()
    }

    if method not in scalers:
        raise ValueError(
            f"Unknown scaling method: {method}"
        )

    scaler = scalers[method]

    if scaler is not None:
        scaler.set_output(transform="pandas")

    return scaler


# ============================================================
# Complete Preprocessing Pipeline
# ============================================================

def build_preprocessor(
    feature_set="raw",
    scaling="standard"
):
    """
    Construct an unfitted preprocessing pipeline.

    Fit the returned pipeline using training data only.
    Reuse the fitted pipeline for validation and testing.
    """

    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"Unknown feature set: {feature_set}"
        )

    feature_transformer = FunctionTransformer(
        func=select_features,
        kw_args={"feature_set": feature_set},
        validate=False
    )

    scaler = create_scaler(scaling)

    pipeline = Pipeline([
        ("features", feature_transformer),
        (
            "scaling",
            scaler if scaler is not None else "passthrough"
        )
    ])

    return pipeline


# ============================================================
# Fold-Safe Preprocessing
# ============================================================

def preprocess_fold(
    X_train,
    X_val,
    feature_set="raw",
    scaling="standard"
):
    """
    Fit preprocessing on training data and transform validation.

    Inputs must contain original sensor frequencies.
    Any training augmentation must be completed beforehand.
    """

    pipeline = build_preprocessor(
        feature_set=feature_set,
        scaling=scaling
    )

    # Fit on training data only
    X_train_processed = pipeline.fit_transform(X_train)

    # Transform validation using fitted pipeline
    X_val_processed = pipeline.transform(X_val)

    if not np.isfinite(
        X_train_processed.to_numpy()
    ).all():
        raise ValueError("Invalid processed training features.")

    if not np.isfinite(
        X_val_processed.to_numpy()
    ).all():
        raise ValueError("Invalid processed validation features.")

    return X_train_processed, X_val_processed, pipeline