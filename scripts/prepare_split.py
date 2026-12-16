"""Clean a completed collection and reserve whole sheets before model selection."""

import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.data_collection.log_scans import (
    COLUMNS,
    PAPER_CLASSES,
    TEST_PATH,
    collection_session,
    sheet_inventory,
)
from scripts.development_data import DEVELOPMENT, MANIFEST, TEST, verify_release_bytes

ROOT = Path(__file__).resolve().parents[1]
TRAIN = "training_scans.csv"
BATCH = "paper_scans_test.csv"
FROZEN_BATCH_SHA256 = "177e4ecd803822c4c7a7630998ef8019825436297aacdd12e4ea5842634d8e9d"
CHANNELS = list(COLUMNS[2:6])
SEED = 42
TARGET = 0.15
FOLDS = 5


def check_rows(frame, mask, message):
    if mask.any():
        raise ValueError(
            f"{message} at source rows {frame.loc[mask, 'source_row'].tolist()}"
        )


def clean_batch(content, training):
    """Keep every valid reading. Stop on ambiguous data instead of dropping records."""
    records = csv.reader(
        io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True
    )
    if tuple(next(records, [])) != COLUMNS:
        raise ValueError("Unexpected test CSV header")
    rows = list(records)
    if not rows or not content.endswith(b"\n"):
        raise ValueError("Empty batch or unfinished final line")
    for i, row in enumerate(rows, 1):
        if len(row) != len(COLUMNS) or any(not value.strip() for value in row):
            raise ValueError(f"Incomplete or extra fields at source row {i}")

    batch = pd.DataFrame(rows, columns=COLUMNS)
    batch.insert(0, "source_row", range(1, len(batch) + 1))
    changes = {}
    for column in ("class", "timestamp", "sheet_id", "color"):
        values = batch[column].str.strip()
        if column in ("class", "color"):
            values = values.str.lower()
        if column == "sheet_id":
            values = values.str.upper()
        changes[column] = batch.loc[values != batch[column], "source_row"].tolist()
        batch[column] = values

    check_rows(batch, ~batch["class"].isin(PAPER_CLASSES), "Unknown class")
    check_rows(batch, batch.sheet_id.str.contains(r"\s"), "Space in sheet ID")
    check_rows(
        batch,
        batch.sheet_id.isin(training.sheet_id.str.upper()),
        "Training sheet reused",
    )
    check_rows(
        batch,
        batch.groupby("sheet_id")["class"].transform("nunique") > 1,
        "Conflicting sheet labels",
    )
    times = pd.to_datetime(batch.timestamp, format="ISO8601", utc=True, errors="coerce")
    check_rows(
        batch,
        times.isna() | ~batch.timestamp.str.contains(r"(?:Z|[+-]\d{2}:\d{2})$"),
        "Invalid timestamp or missing offset",
    )
    for channel in CHANNELS:
        values = pd.to_numeric(batch[channel], errors="coerce").astype("float64")
        check_rows(batch, ~np.isfinite(values) | (values <= 0), f"Invalid {channel}")
        batch[channel] = values

    # A repeated spot signature alone is not proof of a duplicated scan.
    all_scans = pd.concat([training, batch], ignore_index=True)
    instants = pd.to_datetime(all_scans.timestamp, format="ISO8601", utc=True)
    all_scans["instant"] = instants

    def repeated(keys):
        return (
            all_scans.duplicated(keys, keep=False)
            .iloc[len(training) :]
            .reset_index(drop=True)
        )

    check_rows(
        batch, repeated(["instant", *CHANNELS]), "Duplicate scan, verify collection"
    )
    ratio = batch[CHANNELS[:3]].sum(axis=1) / batch.clear_hz
    check_rows(batch, ~np.isfinite(ratio), "Invalid channel ratio")
    flags = {
        "physics_ratio_review": ~ratio.between(0.85, 1.15),
        "timestamp_review": repeated(["instant"]),
        "signature_review": repeated(["class", *CHANNELS]),
    }
    batch["audit_note"] = [
        "|".join(key for key, mask in flags.items() if mask[i]) or "verified_ok"
        for i in batch.index
    ]
    audit = {
        "source_file": BATCH,
        "source_sha256": hashlib.sha256(content).hexdigest(),
        "row_counts": {"before": len(rows), "after": len(batch), "excluded": 0},
        "class_counts": batch["class"].value_counts().to_dict(),
        "rules": [
            "One-based CSV data rows. Trim text, lowercase class/color and uppercase sheet IDs for matching.",
            "All rows require complete logger fields, consistent classes and offset-aware timestamps.",
            "Parse all four channels as finite positive float64 Hz without imputation.",
            "Reject repeated UTC instant plus four readings, including matches to training.",
            "Retain and flag repeated UTC instants, repeated class/channel signatures and RGB sum / clear outside [0.85, 1.15].",
        ],
        "normalized_source_rows": changes,
        "review_source_rows": {
            key: batch.loc[mask, "source_row"].tolist() for key, mask in flags.items()
        },
    }
    return batch, audit


def class_options(counts, rng):
    """One seeded subset per attainable scan count, with the required sheet floor."""
    items = sorted(counts.items())
    rng.shuffle(items)
    minimum = min(2, len(items))
    choices = {(0, 0): ()}
    for sheet, size in items:
        for (total, n), subset in list(choices.items()):
            choices.setdefault((total + size, min(n + 1, minimum)), subset + (sheet,))
    return {total: subset for (total, n), subset in choices.items() if n == minimum}


def select_test(metadata):
    """Minimize total target error, then class target error using only collection metadata."""
    rng = random.Random(SEED)
    candidates = metadata[metadata.source_file == BATCH]
    # Dynamic programming keeps the best class balance for each reachable total.
    plans = {0: (0, ())}
    for label in PAPER_CLASSES:
        counts = candidates.loc[candidates["class"] == label, "sheet_id"].value_counts()
        goal = TARGET * (metadata["class"] == label).sum()
        updated = {}
        for size, sheets in class_options(counts, rng).items():
            for total, (cost, selected) in plans.items():
                score = cost + (size - goal) ** 2
                if total + size not in updated or score < updated[total + size][0]:
                    updated[total + size] = (score, selected + sheets)
        plans = updated
    best = min(plans, key=lambda n: (abs(n - TARGET * len(metadata)), plans[n][0], -n))
    return set(plans[best][1])


def validation_folds(development):
    """Balance scans by class, keeping known sheets intact. Unknown IDs remain scan-level."""
    rng = random.Random(SEED)
    assignments = pd.Series(index=development.index, dtype="Int64")
    for _, group in development.groupby("class"):
        groups = list(group[group.sheet_id != ""].groupby("sheet_id").groups.values())
        groups.extend([i] for i in group.index[group.sheet_id == ""])
        rng.shuffle(groups)
        loads = [0] * FOLDS
        for indices in sorted(groups, key=len, reverse=True):
            fold = loads.index(min(loads))
            assignments.loc[list(indices)] = fold + 1
            loads[fold] += len(indices)
    return assignments


def build_split(training, batch):
    scans = pd.concat(
        [training.assign(source_file=TRAIN), batch.assign(source_file=BATCH)],
        ignore_index=True,
    )
    manifest = scans[["source_file", "source_row", "class", "sheet_id"]].copy()
    held = manifest.sheet_id.isin(select_test(manifest))
    manifest["partition"] = np.where(held, "test", "development")
    manifest["validation_fold"] = validation_folds(manifest[~held])
    known = manifest[manifest.sheet_id != ""].groupby("sheet_id")
    if (
        manifest.duplicated(["source_file", "source_row"]).any()
        or held.iloc[: len(training)].any()
        or not held.any()
        or manifest.loc[~held, "validation_fold"].isna().any()
        or known.partition.nunique().max() > 1
        or known.validation_fold.nunique().max() > 1
    ):
        raise ValueError("Invalid source mapping, sheet overlap or fold assignment")
    return scans[~held], scans[held], manifest


def prepare(root=ROOT, *, archive=False):
    raw, clean, audit = (
        root / "data" / folder for folder in ("data_raw", "data_clean", "audit")
    )
    source = raw / BATCH
    if archive:
        with collection_session():
            sheet_inventory()
            content = TEST_PATH.read_bytes()
            if source.exists() and source.read_bytes() != content:
                raise ValueError("Test archive already exists with different content")
    else:
        content = source.read_bytes()

    if hashlib.sha256(content).hexdigest() != FROZEN_BATCH_SHA256:
        raise ValueError(f"SHA-256 mismatch for {BATCH}. Use the frozen December 16 collection.")

    training_bytes = (clean / "training_scans_clean.csv").read_bytes()
    snapshot_bytes = (raw / TRAIN).read_bytes()
    training = pd.read_csv(
        io.BytesIO(training_bytes),
        keep_default_na=False,
        dtype={"sheet_id": str, "color": str},
    )
    original = pd.read_csv(io.BytesIO(snapshot_bytes), keep_default_na=False)
    train_audit = json.loads(
        (audit / "cleaning_audit_log.json").read_text(encoding="utf-8")
    )
    digest = hashlib.sha256(snapshot_bytes).hexdigest()
    if (
        digest != train_audit["source_sha256"]
        or hashlib.sha256(training_bytes).hexdigest() != train_audit["clean_sha256"]
        or training.source_row.tolist() != list(range(1, 313))
        or not training[list(COLUMNS)].equals(original)
    ):
        raise ValueError(
            "Training snapshot mismatch. Verify the raw data and rerun notebook 02."
        )

    batch, report = clean_batch(content, training)
    development, test, manifest = build_split(training, batch)
    sheet_counts = (
        test.groupby("class").sheet_id.nunique().reindex(PAPER_CLASSES, fill_value=0)
    )
    report["split"] = {
        "training_sha256": digest,
        "seed": SEED,
        "folds": FOLDS,
        "target_test_fraction": TARGET,
        "development": len(development),
        "test": len(test),
        "test_fraction": len(test) / len(manifest),
        "new_to_development": len(batch) - len(test),
        "test_sheets_by_class": sheet_counts.to_dict(),
        "under_two_sheets": sheet_counts[sheet_counts < 2].index.tolist(),
        "rule": "Nearest feasible whole-sheet total after reserving two sheets per class when available. Break ties by squared per-class scan count error. Only new sheets can enter test.",
        "validation": "Known sheets grouped. The 250 unknown IDs use scan-level folds and may be correlated.",
    }
    outputs = {}
    for path, table in ((DEVELOPMENT, development), (TEST, test), (MANIFEST, manifest)):
        payload = table.to_csv(index=False, lineterminator="\n").encode("utf-8")
        verify_release_bytes(path, payload)
        outputs[path] = payload
    report_bytes = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")

    if archive and not source.exists():
        with source.open("xb") as output:
            output.write(content)
    if hashlib.sha256(source.read_bytes()).hexdigest() != report["source_sha256"]:
        raise ValueError("Source changed during preparation")
    for path, payload in outputs.items():
        (root / path).write_bytes(payload)
    (audit / "test_cleaning_audit_log.json").write_bytes(report_bytes)
    return report["split"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Restore the frozen December 16 archive from the matching local test log.",
    )
    print(json.dumps(prepare(archive=parser.parse_args().archive), indent=2))
