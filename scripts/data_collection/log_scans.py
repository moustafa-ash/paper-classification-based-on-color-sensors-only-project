"""Log labeled ESP32 paper scans to paper_scans.csv beside this script."""

import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from threading import Thread


CSV_PATH = Path(__file__).with_name("paper_scans.csv")
COLUMNS = ("timestamp", "class", "red_hz", "green_hz", "blue_hz", "clear_hz")
MAX_LINE_BYTES = 256


def read_labels(labels):
    while True:
        try:
            labels.put(input().strip())
        except (EOFError, OSError):
            labels.put(None)
            return


def prepare_csv(output):
    output.seek(0)
    reader = csv.reader(output)
    header = next(reader, None)
    if header is not None and tuple(header) != COLUMNS:
        raise ValueError("The existing CSV has different columns. Move it before starting a new dataset.")

    writer = csv.writer(output)
    end = output.seek(0, 2)
    if end == 0:
        writer.writerow(COLUMNS)
        output.flush()
    else:
        output.seek(end - 1)
        if output.read(1) != "\n":
            raise ValueError("The existing CSV has an unfinished final line. Repair it before appending.")
        output.seek(0, 2)
    return writer


def collect_scans(connection, output, writer, labels):
    active_label = ""
    scan_label = None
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
            if new_label:
                active_label = new_label
                print(f"Class for the next scan: {active_label!r}. Press SCAN.")
            else:
                print("Enter a non-empty class name.")

        chunk = connection.read_until(size=MAX_LINE_BYTES)
        if not chunk:
            continue

        if discarding_line or len(pending) + len(chunk) > MAX_LINE_BYTES:
            if not discarding_line:
                print("Invalid serial record: line too long. Press SCAN to retry.")
                scan_label = scan_started = None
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
            scan_label = active_label
            scan_started = datetime.now().astimezone().isoformat(timespec="milliseconds")
        elif record == "ERROR":
            scan_label = scan_started = None
            print(f"Scan failed: {payload}")
        elif record == "READY":
            scan_label = scan_started = None
            print("ESP32 ready.")
        elif record == "SCAN":
            fields = payload.split(",")
            try:
                readings = [float(field) for field in fields]
                if len(readings) != 4 or any(not math.isfinite(hz) or hz <= 0 for hz in readings):
                    raise ValueError
            except ValueError:
                print("Invalid scan: expected four positive frequencies. Press SCAN to retry.")
            else:
                if scan_label is None:
                    print("Scan start was missed. Press SCAN again.")
                elif not scan_label:
                    print("Enter a class name, then press SCAN again.")
                else:
                    writer.writerow((scan_started, scan_label, *readings))
                    output.flush()
                    print(f"Saved {scan_label!r}: {', '.join(fields)} Hz (R, G, B, clear)")
            scan_label = scan_started = None
        elif line.startswith("Hz:"):
            print("The ESP32 is running the older sketch. Upload the updated paper_classifier.ino first.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM3", help="Arduino IDE COM port (default: COM3)")
    args = parser.parse_args()

    try:
        import serial
    except ImportError:
        print("Install pySerial first: python -m pip install pyserial", file=sys.stderr)
        return 1

    try:
        with serial.Serial(args.port, 115200, timeout=0.2) as connection:
            with CSV_PATH.open("a+", newline="", encoding="utf-8") as output:
                writer = prepare_csv(output)
                print(f"Connected to {args.port}. Saving to {CSV_PATH}")
                print("Type a class name and press Enter. Type a new name to change classes.")
                print("Press Ctrl+C to stop.")
                labels = SimpleQueue()
                Thread(target=read_labels, args=(labels,), daemon=True).start()
                collect_scans(connection, output, writer, labels)
    except KeyboardInterrupt:
        print(f"\nLogger stopped. Dataset: {CSV_PATH}")
    except serial.SerialException as exc:
        print(f"Serial error on {args.port}: {exc}", file=sys.stderr)
        print("Close Arduino Serial Monitor and check Tools > Port in Arduino IDE.", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"CSV error at {CSV_PATH}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
