"""Log additional training scans from the ESP32."""

import argparse
import csv
import math
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from typing import NamedTuple

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR.parents[1] / "data" / "data_raw"
TRAIN_PATH = DATA_DIR / "paper_scans_train.csv"
TEST_PATH = DATA_DIR / "paper_scans_test.csv"
COLUMNS = (
    "timestamp",
    "class",
    "red_hz",
    "green_hz",
    "blue_hz",
    "clear_hz",
    "sheet_id",
    "color",
)
PAPER_CLASSES = (
    "black matte paper",
    "cardboard",
    "colored craft paper",
    "glossy paper",
    "white printing paper",
)
MAX_LINE_BYTES = 256


class Sheet(NamedTuple):
    paper_class: str
    sheet_id: str
    color: str


@contextmanager
def collection_session():
    """Keep the two sheet inventories consistent even with multiple COM ports."""
    with (DATA_DIR / ".scan.lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(
                "Cannot lock the collection files. Close any other logger first."
            ) from exc
        yield


def read_sheet_classes(path, sheets, *, local=False):
    if not path.exists() or path.stat().st_size == 0:
        return

    with path.open(newline="", encoding="utf-8") as source:
        if local:
            source.buffer.seek(-1, 2)
            if source.buffer.read(1) != b"\n":
                raise ValueError(f"{path.name} has an unfinished final line. Repair it before collecting.")
            source.seek(0)
        reader = csv.DictReader(source, strict=True)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(
                f"{path.name} has unexpected columns. Check the header before collecting."
            )
        for row in reader:
            if None in row or not all(
                value and value.strip() for value in row.values()
            ):
                raise ValueError(
                    f"Incomplete or extra fields in {path.name} at line {reader.line_num}."
                )
            sheet_id = row["sheet_id"].strip().upper()
            paper_class = row["class"].strip().lower()
            if sheets.setdefault(sheet_id, paper_class) != paper_class:
                raise ValueError(
                    f"Sheet {sheet_id} has conflicting classes in {path.name}."
                )


def sheet_inventory():
    # Fresh checkouts have archived batches but no local collection files.
    training = {}
    for path in RAW_DIR.glob("paper_scans_train_*.csv"):
        read_sheet_classes(path, training)
    read_sheet_classes(TRAIN_PATH, training, local=True)
    testing = {}
    read_sheet_classes(RAW_DIR / "paper_scans_test.csv", testing)
    read_sheet_classes(TEST_PATH, testing, local=True)
    overlap = training.keys() & testing.keys()
    if overlap:
        raise ValueError(
            f"Sheet IDs appear in both datasets: {', '.join(sorted(overlap))}"
        )
    return training, testing


def parse_sheet(label, sheets, other_sheets, scan_sheet):
    fields = [field.strip() for field in label.split(",")]
    if len(fields) != 3 or not all(fields):
        raise ValueError(
            "Enter class, sheet ID, color. Use a unique ID for each physical sheet."
        )
    paper_class, sheet_id, color = fields
    paper_class = " ".join(paper_class.lower().split())
    sheet_id = sheet_id.upper()
    if paper_class not in PAPER_CLASSES:
        raise ValueError("Use one of these classes: " + ", ".join(PAPER_CLASSES))
    if any(char.isspace() for char in sheet_id):
        raise ValueError("Use a sheet ID without spaces.")
    if sheet_id in other_sheets:
        raise ValueError(
            f"Sheet {sheet_id} belongs to the other dataset. Use a different physical sheet."
        )
    known_class = sheets.get(sheet_id)
    if scan_sheet and scan_sheet.sheet_id == sheet_id:
        known_class = scan_sheet.paper_class
    if known_class and known_class != paper_class:
        raise ValueError(f"Sheet {sheet_id} is already assigned to {known_class}.")
    return Sheet(paper_class, sheet_id, color.lower())


def read_labels(labels):
    while True:
        try:
            labels.put(input().strip())
        except (EOFError, OSError):
            labels.put(None)
            return


def prepare_csv(output):
    writer = csv.writer(output)
    if output.seek(0, 2) == 0:
        writer.writerow(COLUMNS)
        output.flush()
    return writer


def collect_scans(connection, output, writer, labels, sheets, other_sheets):
    active_sheet = None
    scan_sheet = None
    scan_started = None
    pending = b""
    discarding_line = False

    while True:
        try:
            new_label = labels.get_nowait()
        except Empty:
            pass
        else:
            if new_label is None:
                return
            try:
                active_sheet = parse_sheet(new_label, sheets, other_sheets, scan_sheet)
            except ValueError as exc:
                active_sheet = None
                print(f"Scanning paused. {exc}")
            else:
                print(
                    f"Ready: {active_sheet.paper_class}, {active_sheet.sheet_id}, {active_sheet.color}. Press SCAN."
                )

        chunk = connection.read_until(size=MAX_LINE_BYTES)
        if not chunk:
            continue

        if discarding_line or len(pending) + len(chunk) > MAX_LINE_BYTES:
            if not discarding_line:
                print("Invalid serial record: line too long. Press SCAN to retry.")
                scan_sheet = scan_started = None
            discarding_line = not chunk.endswith(b"\n")
            pending = b""
            continue
        pending += chunk
        if not pending.endswith(b"\n"):
            continue

        line = pending.decode("utf-8", errors="replace").strip()
        pending = b""
        record, _, payload = line.partition(",")

        if record == "SCAN_BEGIN" and not payload:
            scan_sheet = active_sheet
            scan_started = (
                datetime.now().astimezone().isoformat(timespec="milliseconds")
            )
        elif record == "ERROR":
            scan_sheet = scan_started = None
            print(f"Scan failed: {payload}")
        elif record == "READY":
            scan_sheet = scan_started = None
            print("ESP32 ready.")
        elif record == "SCAN":
            fields = payload.split(",")
            try:
                readings = [float(field) for field in fields]
                if len(readings) != 4 or any(
                    not math.isfinite(hz) or hz <= 0 for hz in readings
                ):
                    raise ValueError
            except ValueError:
                print(
                    "Invalid scan: expected four positive frequencies. Press SCAN to retry."
                )
            else:
                if scan_started is None:
                    print("Scan start was missed. Press SCAN again.")
                elif scan_sheet is None:
                    print(
                        "Enter class, sheet ID, color and wait for Ready before scanning."
                    )
                else:
                    paper_class, sheet_id, color = scan_sheet
                    writer.writerow(
                        (scan_started, paper_class, *readings, sheet_id, color)
                    )
                    output.flush()
                    sheets[sheet_id] = paper_class
                    print(
                        f"Saved {paper_class}, {sheet_id}, {color}: {', '.join(fields)} Hz (R, G, B, clear)"
                    )
            scan_sheet = scan_started = None
        else:
            scan_sheet = scan_started = None
            if line.startswith("Hz:"):
                print(
                    "The ESP32 is running the older sketch. Upload the updated paper_classifier.ino first."
                )


def main(*, test=False):
    dataset = "test" if test else "training"
    csv_path = TEST_PATH if test else TRAIN_PATH
    parser = argparse.ArgumentParser(
        description=f"Collect {dataset} scans in {csv_path.name}."
    )
    parser.add_argument(
        "--port", default="COM3", help="Arduino IDE COM port (default: COM3)"
    )
    args = parser.parse_args()

    try:
        import serial
    except ImportError:
        print("Install pySerial first: python -m pip install pyserial", file=sys.stderr)
        return 1

    try:
        with collection_session():
            training, testing = sheet_inventory()
            sheets, other_sheets = (testing, training) if test else (training, testing)
            with (
                serial.Serial(args.port, 115200, timeout=0.2) as connection,
                csv_path.open("a+", newline="", encoding="utf-8") as output,
            ):
                writer = prepare_csv(output)
                print(f"{dataset.upper()} | {args.port} | Saving to {csv_path}")
                if test:
                    print("Use new physical sheets eligible for the independent holdout.")
                print("Classes: " + ", ".join(PAPER_CLASSES))
                print("Enter class, sheet ID, color (example: colored craft paper, <unused ID>, red).")
                print("For a new sheet, choose an unused ID without spaces across both datasets.")
                print("Reuse that ID for every spot and color on the same sheet.")
                print(
                    "Wait for Ready. Press SCAN for each spot. Enter a new line for each new sheet or color."
                )
                print("Press Ctrl+C to stop.")
                labels = SimpleQueue()
                Thread(target=read_labels, args=(labels,), daemon=True).start()
                collect_scans(connection, output, writer, labels, sheets, other_sheets)
    except KeyboardInterrupt:
        print(f"\nLogger stopped. Dataset: {csv_path}")
    except serial.SerialException as exc:
        print(f"Serial error on {args.port}: {exc}", file=sys.stderr)
        print(
            "Close Arduino Serial Monitor and check Tools > Port in Arduino IDE.",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, csv.Error) as exc:
        print(f"Collection error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
