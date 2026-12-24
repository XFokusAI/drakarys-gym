#!/usr/bin/env python3
"""
Local match playout server for Drakarys RL recordings.

Serves a zero-dependency web viewer styled like xfokus-ai with autoplay,
previous-state, next-state, restart, and speed controls.

Usage:
    python3 playout.py                           # serve ./recordings
    python3 playout.py recordings/match.json     # open a specific match file
    python3 playout.py ./my_recordings --port 8765 --no-open
"""

import argparse
import json
import sys
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent))

from match_recorder import list_recordings, load_recording

VIEWER_HTML = Path(__file__).parent / "viewer" / "index.html"


def make_handler(record_dir: Path, default_file: Optional[str] = None):
    class PlayoutHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload, status=HTTPStatus.OK):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, path: Path):
            body = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path

            if route in ("/", "/index.html"):
                if not VIEWER_HTML.exists():
                    self.send_error(HTTPStatus.NOT_FOUND, "viewer/index.html not found")
                    return
                self._send_html(VIEWER_HTML)
                return

            if route == "/api/matches":
                matches = list_recordings(record_dir)
                self._send_json({
                    "recordDir": str(record_dir),
                    "defaultFile": default_file,
                    "matches": matches,
                })
                return

            if route.startswith("/api/matches/"):
                name = urllib.parse.unquote(route[len("/api/matches/"):])
                if "/" in name or "\\" in name or name in ("", ".", ".."):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid filename")
                    return
                target = (record_dir / name).resolve()
                if target.parent != record_dir.resolve() or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Match file not found")
                    return
                try:
                    self._send_json(load_recording(target))
                except (OSError, json.JSONDecodeError) as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def log_message(self, format, *args):
            # Keep terminal output clean during playback
            pass

    return PlayoutHandler


def main():
    parser = argparse.ArgumentParser(description="Drakarys match playout viewer")
    parser.add_argument(
        "target",
        nargs="?",
        default="recordings",
        help="Path to recordings directory or a single recorded match .json file",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default 8765)")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    target = Path(args.target).resolve()
    if target.is_file():
        record_dir = target.parent
        default_file = target.name
    else:
        record_dir = target
        default_file = None

    server = ThreadingHTTPServer((args.host, args.port), make_handler(record_dir, default_file))
    url = f"http://{args.host}:{args.port}"
    print(f"Drakarys playout viewer running at {url}")
    print(f"Recordings directory: {record_dir}")
    if default_file:
        print(f"Opening match: {default_file}")
    print("Press Ctrl+C to stop.")

    if not args.no_open:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
