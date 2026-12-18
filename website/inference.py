"""Run the exported Random Forest and its fitted scaler with standard Python."""

import gzip
import json
import math
from pathlib import Path
from struct import pack, unpack

CHANNELS = ("red_hz", "green_hz", "blue_hz", "clear_hz")
MODEL = Path(__file__).resolve().parent / "models/forest.json.gz"


def load_model():
    with gzip.open(MODEL, "rt", encoding="utf-8") as file:
        return json.load(file)


def predict(readings, model):
    red, green, blue, clear = (readings[channel] for channel in CHANNELS)
    total = red + green + blue
    if not math.isfinite(total):
        raise ValueError("Combined sensor frequency exceeds the model input range.")
    features = (clear, red / total, green / total)
    standardized = [
        (feature - mean) / scale
        for feature, mean, scale in zip(features, model["mean"], model["scale"], strict=True)
    ]
    # The forest compares float32 features with the original double-precision thresholds.
    features = unpack("<3f", pack("<3f", *standardized))
    if not all(map(math.isfinite, features)):
        raise ValueError("Sensor frequency exceeds the model input range.")
    votes = [0.0] * len(model["classes"])
    trees = model["trees"]
    for tree in trees:
        node = tree[0]
        # A branch has four fields. A leaf has one probability for each of
        # the five classes, in the order saved by the original estimator.
        while len(node) == 4:
            feature, threshold, left, right = node
            node = tree[left if features[feature] <= threshold else right]
        for index, probability in enumerate(node):
            votes[index] += probability
    probabilities = [vote / len(trees) for vote in votes]
    return model["classes"][max(range(len(probabilities)), key=probabilities.__getitem__)]
