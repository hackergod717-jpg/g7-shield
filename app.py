#!/usr/bin/env python3
"""G7 Shield AI web app — stdlib HTTP server, no external dependencies.

Run:  python3 app.py            (http://127.0.0.1:8765)
API:  POST /api/chat            {"message": "..."}
      POST /api/analyze-url     {"url": "..."}
      POST /api/analyze-message {"text": "..."}
Password strength is checked in the browser only; passwords are never
sent to this server by design.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from analyzers import analyze_message, analyze_url  # noqa: E402
from model import CyberModel  # noqa: E402

MODEL = CyberModel(ROOT / "model")
INDEX = (ROOT / "static" / "index.html").read_bytes()
MAX_BODY = 16_384


class Handler(BaseHTTPRequestHandler):
    server_version = "G7Shield/0.1"

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'unsafe-inline'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode(),
                   "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, INDEX, "text/html; charset=utf-8")
        elif self.path == "/health":
            self._json(200, {"status": "ok", "model": "G7 Shield AI v0.1.0",
                             "intents": len(MODEL.labels)})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            self._json(413, {"error": "invalid body size"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._json(400, {"error": "invalid json"})
            return
        if self.path == "/api/chat":
            message = str(payload.get("message", ""))[:2000]
            self._json(200, MODEL.predict(message))
        elif self.path == "/api/analyze-url":
            self._json(200, analyze_url(str(payload.get("url", ""))[:2000]))
        elif self.path == "/api/analyze-message":
            self._json(200, analyze_message(str(payload.get("text", ""))[:4000]))
        else:
            self._json(404, {"error": "not found"})

    def log_message(self, *args) -> None:  # keep console quiet, no user data in logs
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"🛡️ G7 Shield AI يعمل على http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
