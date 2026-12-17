"""Load the frozen December 16 development release or package it for handoff."""

import argparse
import ast
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ["red_hz", "green_hz", "blue_hz", "clear_hz"]
KEY = ["source_file", "source_row"]
IDENTITY = [*KEY, "class", "sheet_id"]
MANIFEST_COLUMNS = [*IDENTITY, "partition", "validation_fold"]
SCAN_COLUMNS = ["source_row", "timestamp", "class", *CHANNELS, "sheet_id", "color",
                "audit_note", "source_file"]
MANIFEST = Path("data/audit/split_manifest.csv")
DEVELOPMENT = Path("data/data_clean/development_scans_clean.csv")
TEST = Path("data/data_clean/test_scans_clean.csv")
EDA_NOTEBOOK = Path("notebooks/03_final_eda.ipynb")
PREPROCESSING_NOTEBOOK = Path("notebooks/04_Preprocessing.ipynb")
AUGMENTATION_NOTEBOOK = Path("notebooks/05_Data_Augmentation.ipynb")
TRAIN_SOURCE = "training_scans.csv"
BATCH_SOURCE = "paper_scans_test.csv"
FOLDS = ("1", "2", "3", "4", "5")

# Pin the independently verified release, even if someone edits a local audit.
FROZEN_SHA256 = {
    MANIFEST: "503e1620dddbb682b70b7c16945b020f2f7d0eeee521a0d0d471ba6e493a1009",
    DEVELOPMENT: "1a8b83a8f6d4b42657f72b577ba73f8e3b0dba55a83b92d8dacf607285235ee5",
    TEST: "ae96b61909d50f3213ef60784570813cff362f29e7f033b9da555719d9590e3f",
}
BUNDLE_FILES = (
    DEVELOPMENT, MANIFEST, EDA_NOTEBOOK, PREPROCESSING_NOTEBOOK, AUGMENTATION_NOTEBOOK,
    Path("scripts/development_data.py"), Path("scripts/augmentation.py"), Path("scripts/preprocessing.py"),
    Path("requirements-augmentation.txt"), Path("tests/test_augmentation.py"), Path("tests/test_preprocessing.py"),
    Path("docs/research/evaluation-handoff.md"),
)


def verify_release_bytes(path, content):
    if sha256(content).hexdigest() != FROZEN_SHA256[path]:
        raise ValueError(f"SHA-256 mismatch for frozen release file: {path.as_posix()}")


def verified_bytes(root, path):
    try:
        content = (root / path).read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"Missing frozen release file: {path.as_posix()}") from exc
    verify_release_bytes(path, content)
    return content


def read_csv(content, columns):
    table = pd.read_csv(BytesIO(content), keep_default_na=False,
                        dtype={"source_row": int, "sheet_id": str, "validation_fold": str})
    if list(table.columns) != columns:
        raise ValueError("Unexpected columns in the frozen release")
    return table


def validate_manifest(manifest):
    expected_keys = {(TRAIN_SOURCE, row) for row in range(1, 313)}
    expected_keys.update((BATCH_SOURCE, row) for row in range(1, 220))
    if manifest.duplicated(KEY).any() or set(manifest[KEY].itertuples(index=False, name=None)) != expected_keys:
        raise ValueError("Manifest must contain every frozen source row exactly once")

    development = manifest[manifest.partition == "development"]
    test = manifest[manifest.partition == "test"]
    if len(development) != 451 or len(test) != 80:
        raise ValueError("Manifest must contain the frozen 451 development and 80 test rows")
    if (not development.validation_fold.isin(FOLDS).all()
            or not test.validation_fold.eq("").all()):
        raise ValueError("Development folds must be 1–5 and test folds must be blank")

    legacy = manifest.source_file.eq(TRAIN_SOURCE) & manifest.source_row.le(250)
    if (not test.source_file.eq(BATCH_SOURCE).all()
            or not manifest.sheet_id.eq("").equals(legacy)):
        raise ValueError("Invalid test source or missing sheet identity in the manifest")
    known = manifest[~legacy]
    grouped = known.groupby("sheet_id")[["class", "partition", "validation_fold"]].nunique()
    if grouped.gt(1).any(axis=None):
        raise ValueError("A known sheet has conflicting classes, partitions or folds")

    labels = sorted(manifest["class"].unique())
    fold_coverage = development.groupby("validation_fold")["class"].nunique().reindex(FOLDS, fill_value=0)
    test_coverage = test.groupby("class").sheet_id.nunique().reindex(labels, fill_value=0)
    if len(labels) != 5 or not fold_coverage.eq(5).all() or not test_coverage.ge(2).all():
        raise ValueError("Incomplete class coverage in validation or test")


def load_partition(root, path, manifest, partition):
    scans = read_csv(verified_bytes(root, path), SCAN_COLUMNS)
    expected = manifest.loc[manifest.partition == partition, [*IDENTITY, "validation_fold"]]
    matched = scans.merge(expected, on=IDENTITY, validate="one_to_one")
    if len(matched) != len(scans) or len(matched) != len(expected):
        raise ValueError(f"{partition.capitalize()} export does not match the manifest")
    readings = matched[CHANNELS].to_numpy(dtype=float)
    if not np.isfinite(readings).all() or (readings <= 0).any():
        raise ValueError(f"Invalid sensor frequencies in the {partition} export")
    return matched


def load_development(root=ROOT):
    """Return verified scans with integer folds, plus the sensor-free split manifest."""
    manifest = read_csv(verified_bytes(root, MANIFEST), MANIFEST_COLUMNS)
    validate_manifest(manifest)
    scans = load_partition(root, DEVELOPMENT, manifest, "development")
    scans["validation_fold"] = scans.validation_fold.astype(int)
    return scans, manifest


def load_final_test(root, manifest):
    """Verify the held-out export for the evaluation owner after model selection."""
    return load_partition(root, TEST, manifest, "test")


def write_bundle(output, root=ROOT):
    """Export the approved development files without either holdout CSV or audit."""
    load_development(root)
    contents = {
        path: verified_bytes(root, path) if path in FROZEN_SHA256 else (root / path).read_bytes()
        for path in BUNDLE_FILES
    }
    notebooks = {path: json.loads(contents[path])
                 for path in (EDA_NOTEBOOK, PREPROCESSING_NOTEBOOK, AUGMENTATION_NOTEBOOK)}
    code = [
        (cell.get("id"), ast.parse("".join(cell["source"])))
        for cell in notebooks[EDA_NOTEBOOK]["cells"]
        if cell["cell_type"] == "code"
    ]
    inputs = next(tree for cell_id, tree in code if cell_id == "inputs")
    flag = "FINAL_EVALUATION_COMPLETE"
    disabled = any(
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == flag
        and isinstance(node.value, ast.Constant)
        and node.value.value is False
        for node in inputs.body
    )
    writes = sum(
        isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == flag
        for _, tree in code
        for node in ast.walk(tree)
    )
    if not disabled or writes != 1:
        raise ValueError("Disable the final comparison before exporting the development bundle")
    for path, notebook in notebooks.items():
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                cell.update(outputs=[], execution_count=None)
        notebook["metadata"].pop("widgets", None)
        contents[path] = (json.dumps(notebook, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as bundle:
        for path, content in contents.items():
            bundle.writestr(path.as_posix(), content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path, metavar="ZIP_PATH")
    output = parser.parse_args().bundle
    write_bundle(output)
    print(f"Created {output}")
