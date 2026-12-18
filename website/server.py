"""Serve the scan dashboard and run the bundled paper classifier."""

import argparse
import json
import hashlib
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from inference import CHANNELS, load_model, predict

ROOT = Path(__file__).resolve().parent
ASSETS = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/dashboard": ("dashboard.html", "text/html"),
    "/dashboard.js": ("dashboard.js", "text/javascript"),
}
FIGURES = {path.name for path in (ROOT / "static").glob("*.png")}
MODEL_HASH = "129562940de758fc820643206ffbd2e4a49bb8f6205a27c0d71af77b0b1d9ce4"

# Recorded development scans in red, green, blue, clear order.
SAMPLE_SCANS = (
    (2232.1, 2270.7, 2500.0, 6738.5),
    (1046.5, 770.2, 662.4, 2392.3),
    (234.3, 230.1, 248.2, 705.6),
    (1923.1, 2540.7, 2857.1, 7267.4),
    (1247.5, 1296.7, 1448.4, 3900.2),
)


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, data):
        self.send_bytes(status, "application/json", json.dumps(data).encode())

    def do_GET(self):
        if self.path == "/api/samples":
            self.send_json(200, [dict(zip(CHANNELS, row)) for row in SAMPLE_SCANS])
        elif self.path in ASSETS:
            filename, content_type = ASSETS[self.path]
            self.send_bytes(200, content_type, (ROOT / "static" / filename).read_bytes())
        elif self.path.startswith("/figures/") and self.path[9:] in FIGURES:
            self.send_bytes(200, "image/png", (ROOT / "static" / self.path[9:]).read_bytes())
        else:
            self.send_json(404, {"error": "Page not found."})

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_json(404, {"error": "Page not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Send sensor readings as JSON."})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 1024:
                raise ValueError
            readings = json.loads(self.rfile.read(length))
            if not isinstance(readings, dict) or readings.keys() != set(CHANNELS):
                raise ValueError
            if any(type(value) not in (int, float) or not math.isfinite(value)
                   or value <= 0 for value in readings.values()):
                raise ValueError
        except (ValueError, OverflowError):
            self.send_json(400, {"error": "Each of the four frequencies must be a positive, finite number."})
            return
        try:
            label = predict(readings, self.server.model)
        except (ValueError, OverflowError) as error:
            self.log_error("Inference rejected scan: %s", error)
            self.send_json(422, {"error": "The model could not classify these readings. Try another scan."})
            return
        except Exception as error:
            self.log_error("Inference failed: %s", error)
            self.send_json(500, {"error": "Model inference failed. Check the server terminal."})
            return
        self.send_json(200, {"paper_type": str(label)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    model_path = ROOT / "models/forest.json.gz"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != MODEL_HASH:
        raise ValueError("Bundled model failed integrity verification.")
    model = load_model()
    if model.get("source_sha256") != "29706c210d5269ef7b2f087d48afcb491bd6de28a944864d5bd8babc3651d046":
        raise ValueError("Bundled model does not identify the locked C03-T03 release.")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.model = model
        print(f"Open http://127.0.0.1:{server.server_port} in Chrome or Edge", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
