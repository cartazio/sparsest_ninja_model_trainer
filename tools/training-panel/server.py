#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Local-only live training panel.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


PANEL_DIR = Path(__file__).resolve().parent
REPO_ROOT = PANEL_DIR.parents[1]


def latest_metrics() -> Path:
    candidates = list((REPO_ROOT / "tmp").glob("*.metrics.log"))
    if not candidates:
        return REPO_ROOT / "tmp" / "training.metrics.log"
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


class PanelHandler(SimpleHTTPRequestHandler):
    metrics_path: Path

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PANEL_DIR), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:
        request = urlparse(self.path)
        if request.path == "/api/metrics":
            self.send_metrics(parse_qs(request.query))
            return
        if request.path == "/":
            self.path = "/index.html"
        super().do_GET()

    def send_metrics(self, query: dict[str, list[str]]) -> None:
        try:
            after = max(0, int(query.get("after", ["0"])[0]))
        except ValueError:
            after = 0
        records: list[dict] = []
        lines: list[str] = []
        if self.metrics_path.exists():
            lines = self.metrics_path.read_text(encoding="utf-8").splitlines()
        reset = after > len(lines)
        if reset:
            after = 0
        for line in lines[after:]:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        payload = json.dumps(
            {
                "next": len(lines),
                "reset": reset,
                "records": records,
                "source": str(self.metrics_path),
            },
            separators=(",", ":"),
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=latest_metrics())
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    PanelHandler.metrics_path = args.metrics.resolve()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), PanelHandler)
    print(f"Training panel: http://127.0.0.1:{args.port}")
    print(f"Metrics: {PanelHandler.metrics_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        threading.Thread(target=server.shutdown, daemon=True).start()
        server.server_close()


if __name__ == "__main__":
    main()
