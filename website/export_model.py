"""Rebuild the portable model from the specific locked project release.

This optional tool requires joblib 1.6.0 and NumPy 2.5.5. It reads the original
model's numeric state without importing scikit-learn.
"""

import argparse
import gzip
import hashlib
import io
import json
import zlib
from pathlib import Path

from joblib.numpy_pickle import NumpyUnpickler

ROOT = Path(__file__).resolve().parent
SOURCE_HASH = "29706c210d5269ef7b2f087d48afcb491bd6de28a944864d5bd8babc3651d046"
MODEL_RECORDS = {
    ("scripts.preprocessing", "select_features"),
    ("sklearn.ensemble._forest", "RandomForestClassifier"),
    ("sklearn.pipeline", "Pipeline"),
    ("sklearn.preprocessing._data", "StandardScaler"),
    ("sklearn.preprocessing._function_transformer", "FunctionTransformer"),
    ("sklearn.tree._classes", "DecisionTreeClassifier"),
    ("sklearn.tree._tree", "Tree"),
}
ARRAY_GLOBALS = {
    ("joblib.numpy_pickle", "NumpyArrayWrapper"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
}


class Record:
    def __new__(cls, *_args):
        return object.__new__(cls)


class ModelReader(NumpyUnpickler):
    def find_class(self, module, name):
        if (module, name) in MODEL_RECORDS:
            return Record
        if (module, name) in ARRAY_GLOBALS:
            return super().find_class(module, name)
        raise ValueError(f"Unexpected reference in the model release: {module}.{name}")


def read_pipeline(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_HASH:
        raise ValueError("The file does not match the project's locked Random Forest.")
    return ModelReader(str(path), io.BytesIO(zlib.decompress(source)), True).load()


def export(path):
    pipeline = dict(read_pipeline(path).steps)
    preprocessing = dict(pipeline["preprocessing"].steps)
    scaler = preprocessing["scaling"]
    forest = pipeline["classifier"]
    if (preprocessing["features"].kw_args != {"feature_set": "combined"}
            or list(scaler.feature_names_in_) != ["clear_hz", "red_proportion", "green_proportion"]
            or not scaler.with_mean or not scaler.with_std or forest.n_outputs_ != 1):
        raise ValueError("Unexpected feature configuration.")
    trees = []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        nodes = []
        for node, value in zip(tree.nodes, tree.values, strict=True):
            if node["left_child"] == -1:
                nodes.append([float(probability) for probability in value[0]])
            elif node["split_kind"] == 0:
                nodes.append([int(node["feature"]), float(node["threshold"]),
                              int(node["left_child"]), int(node["right_child"])])
            else:
                raise ValueError("Expected a numeric decision-tree split.")
        trees.append(nodes)
    model = {
        "source_sha256": SOURCE_HASH,
        "classes": forest.classes_.tolist(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "trees": trees,
    }
    data = json.dumps(model, separators=(",", ":"), allow_nan=False).encode()
    (ROOT / "models/forest.json.gz").write_bytes(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joblib_model", type=Path)
    export(parser.parse_args().joblib_model)
