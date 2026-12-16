
"""Training-only class imbalance and augmentation utilities."""

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE


# ============================================================
# Configuration
# ============================================================

RANDOM_STATE = 42
NOISE_STD = 0.02
SMOTE_K_NEIGHBORS = 5


# ============================================================
# Strategy 1: Unmodified Baseline
# ============================================================

def apply_baseline(X_train, y_train):
    """Return original training samples without augmentation."""

    return X_train.copy(), y_train.copy()


# ============================================================
# Strategy 2: Class Weights
# ============================================================

def get_class_weights(y_train):
    """Calculate balanced weights from training labels only."""

    classes = np.sort(y_train.unique())

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train.to_numpy()
    )

    return {
        label: float(weight)
        for label, weight in zip(classes, weights)
    }


# ============================================================
# Strategy 3: SMOTE
# ============================================================

def apply_smote(
    X_train,
    y_train,
    random_state=RANDOM_STATE
):
    """Generate balanced training samples using SMOTE."""

    # Check minimum class size
    min_class_count = y_train.value_counts().min()

    if min_class_count <= SMOTE_K_NEIGHBORS:
        raise ValueError(
            "Not enough samples for the selected SMOTE neighbors."
        )

    # Fit scaling exclusively on training data
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X_train)

    # Configure SMOTE
    smote = SMOTE(
        sampling_strategy="auto",
        k_neighbors=SMOTE_K_NEIGHBORS,
        random_state=random_state
    )

    # Generate synthetic samples
    X_resampled, y_resampled = smote.fit_resample(
        X_scaled,
        y_train.to_numpy()
    )

    # Restore original frequency units
    X_resampled = scaler.inverse_transform(X_resampled)

    X_resampled = pd.DataFrame(
        X_resampled,
        columns=X_train.columns
    )

    y_resampled = pd.Series(
        y_resampled,
        name=y_train.name
    )

    # Preserve exact original sensor readings
    X_resampled.iloc[:len(X_train)] = X_train.to_numpy()

    # Verify generated frequencies
    if not np.isfinite(X_resampled.to_numpy()).all():
        raise ValueError("Nonfinite sensor readings detected.")

    if not (X_resampled.to_numpy() > 0).all():
        raise ValueError("Nonpositive sensor readings detected.")

    return X_resampled, y_resampled


# ============================================================
# Strategy 4: Gaussian Noise Augmentation
# ============================================================

def apply_gaussian_noise(
    X_train,
    y_train,
    noise_std=NOISE_STD,
    random_state=RANDOM_STATE
):
    """
    Generate balanced training samples using Gaussian noise.

    The default relative noise standard deviation of 2%
    is an exploratory assumption, not measured calibration.
    """

    # Validate noise parameter
    if not np.isfinite(noise_std) or noise_std <= 0:
        raise ValueError(
            "Noise standard deviation must be positive."
        )

    # Initialize reproducible random generator
    rng = np.random.default_rng(random_state)

    # Preserve original training samples
    X_real = X_train.reset_index(drop=True).copy()
    y_real = y_train.reset_index(drop=True).copy()

    # Determine balancing target
    class_counts = y_real.value_counts()
    target_count = class_counts.max()

    synthetic_features = []
    synthetic_labels = []

    # Generate samples for each minority class
    for label, count in class_counts.items():

        needed = int(target_count - count)

        if needed == 0:
            continue

        class_samples = X_real.loc[
            y_real == label
        ].to_numpy(dtype=float)

        generated = []
        attempts = 0

        while len(generated) < needed:

            attempts += 1

            if attempts > needed * 100:
                raise RuntimeError(
                    "Unable to generate valid synthetic samples."
                )

            # Select an original sample
            original = class_samples[
                rng.integers(len(class_samples))
            ]

            # Generate relative Gaussian noise
            noise = rng.normal(
                loc=0.0,
                scale=noise_std * original
            )

            # Create synthetic sensor readings
            synthetic = original + noise

            # Reject invalid readings
            if (
                np.isfinite(synthetic).all()
                and (synthetic > 0).all()
            ):
                generated.append(synthetic)

        synthetic_features.extend(generated)
        synthetic_labels.extend([label] * needed)

    # Convert synthetic samples to pandas objects
    X_synthetic = pd.DataFrame(
        synthetic_features,
        columns=X_real.columns
    )

    y_synthetic = pd.Series(
        synthetic_labels,
        name=y_real.name,
        dtype=y_real.dtype
    )

    # Combine real and synthetic samples
    X_augmented = pd.concat(
        [X_real, X_synthetic],
        ignore_index=True
    )

    y_augmented = pd.concat(
        [y_real, y_synthetic],
        ignore_index=True
    )

    return X_augmented, y_augmented

# ============================================================
# Gaussian Noise with Source Provenance
# ============================================================

def apply_gaussian_noise_with_provenance(
    X_train,
    y_train,
    source_ids,
    fold,
    noise_std=NOISE_STD,
    random_state=RANDOM_STATE
):
    """Generate Gaussian samples and record their real sources."""

    if not np.isfinite(noise_std) or noise_std <= 0:
        raise ValueError("Noise standard deviation must be positive.")

    if not X_train.index.equals(y_train.index):
        raise ValueError("Features and labels are not aligned.")

    if not X_train.index.equals(source_ids.index):
        raise ValueError("Source references are not aligned.")

    if source_ids.isna().any() or not source_ids.is_unique:
        raise ValueError("Invalid source references.")

    rng = np.random.default_rng(random_state)

    X_real = X_train.reset_index(drop=True).copy()
    y_real = y_train.reset_index(drop=True).copy()
    sources = source_ids.reset_index(drop=True)

    class_counts = y_real.value_counts()
    target_count = class_counts.max()

    synthetic_features = []
    synthetic_labels = []
    provenance_records = []

    for label, count in class_counts.items():

        needed = int(target_count - count)

        if needed == 0:
            continue

        positions = np.flatnonzero(
            y_real.to_numpy() == label
        )

        generated = 0
        attempts = 0

        while generated < needed:

            attempts += 1

            if attempts > needed * 100:
                raise RuntimeError(
                    "Unable to generate valid synthetic samples."
                )

            position = positions[
                rng.integers(len(positions))
            ]

            original = X_real.iloc[
                position
            ].to_numpy(dtype=float)

            noise = rng.normal(
                loc=0.0,
                scale=noise_std * original
            )

            synthetic = original + noise

            if not (
                np.isfinite(synthetic).all()
                and (synthetic > 0).all()
            ):
                continue

            synthetic_features.append(synthetic)
            synthetic_labels.append(label)

            record = {
                "synthetic_id": (
                    f"gaussian_f{fold}_"
                    f"{len(synthetic_features):04d}"
                ),
                "strategy": "Gaussian Noise",
                "fold": int(fold),
                "class": label,
                "source_id": sources.iloc[position],
                "random_state": random_state,
                "relative_noise_std": noise_std,
                "is_synthetic": True
            }

            for channel, perturbation in zip(
                X_real.columns, noise
            ):
                record[f"{channel}_noise"] = float(
                    perturbation
                )

            provenance_records.append(record)

            generated += 1

    X_synthetic = pd.DataFrame(
        synthetic_features,
        columns=X_real.columns
    )

    y_synthetic = pd.Series(
        synthetic_labels,
        name=y_real.name,
        dtype=y_real.dtype
    )

    X_augmented = pd.concat(
        [X_real, X_synthetic],
        ignore_index=True
    )

    y_augmented = pd.concat(
        [y_real, y_synthetic],
        ignore_index=True
    )

    provenance = pd.DataFrame(provenance_records)

    return X_augmented, y_augmented, provenance

# ============================================================
# SMOTE with Source Provenance
# ============================================================

class TrackedSMOTE(SMOTE):
    """Record the actual parent samples used by SMOTE."""

    def _generate_samples(
        self,
        X,
        nn_data,
        nn_num,
        rows,
        cols,
        steps,
        y_type=None,
        y=None
    ):

        self.generation_records.append({
            "class": y_type,
            "parent_a": rows.copy(),
            "parent_b": nn_num[rows, cols].copy(),
            "lambda": steps.ravel().copy()
        })

        return super()._generate_samples(
            X,
            nn_data,
            nn_num,
            rows,
            cols,
            steps,
            y_type,
            y
        )


def apply_smote_with_provenance(
    X_train,
    y_train,
    source_ids,
    fold,
    random_state=RANDOM_STATE
):
    """Apply SMOTE and record synthetic sample parent sources."""

    if not X_train.index.equals(y_train.index):
        raise ValueError("Features and labels are not aligned.")

    if not X_train.index.equals(source_ids.index):
        raise ValueError("Source references are not aligned.")

    if source_ids.isna().any() or not source_ids.is_unique:
        raise ValueError("Invalid source references.")

    if y_train.value_counts().min() <= SMOTE_K_NEIGHBORS:
        raise ValueError("Insufficient samples for SMOTE.")

    X_real = X_train.reset_index(drop=True).copy()
    y_real = y_train.reset_index(drop=True).copy()
    sources = source_ids.reset_index(drop=True)

    # Fit scaling on training observations only
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_real)

    # Initialize tracked SMOTE
    smote = TrackedSMOTE(
        sampling_strategy="auto",
        k_neighbors=SMOTE_K_NEIGHBORS,
        random_state=random_state
    )

    smote.generation_records = []

    X_resampled, y_resampled = smote.fit_resample(
        X_scaled,
        y_real.to_numpy()
    )

    # Restore original sensor frequency units
    X_resampled = scaler.inverse_transform(X_resampled)

    X_resampled = pd.DataFrame(
        X_resampled,
        columns=X_real.columns
    )

    y_resampled = pd.Series(
        y_resampled,
        name=y_real.name
    )

    # Preserve exact original observations
    X_resampled.iloc[:len(X_real)] = X_real.to_numpy()

    if not np.isfinite(X_resampled.to_numpy()).all():
        raise ValueError("Nonfinite sensor readings detected.")

    if not (X_resampled.to_numpy() > 0).all():
        raise ValueError("Nonpositive sensor readings detected.")

    provenance_records = []

    # Convert class-local parent positions into source IDs
    for batch in smote.generation_records:

        label = batch["class"]

        class_positions = np.flatnonzero(
            y_real.to_numpy() == label
        )

        for a, b, coefficient in zip(
            batch["parent_a"],
            batch["parent_b"],
            batch["lambda"]
        ):

            position_a = class_positions[a]
            position_b = class_positions[b]

            provenance_records.append({
                "synthetic_id": (
                    f"smote_f{fold}_"
                    f"{len(provenance_records) + 1:04d}"
                ),
                "strategy": "SMOTE",
                "fold": int(fold),
                "class": label,
                "source_id_a": sources.iloc[position_a],
                "source_id_b": sources.iloc[position_b],
                "lambda": float(coefficient),
                "random_state": random_state,
                "k_neighbors": SMOTE_K_NEIGHBORS,
                "sampling_strategy": "auto",
                "is_synthetic": True
            })

    provenance = pd.DataFrame(provenance_records)

    return X_resampled, y_resampled, provenance
