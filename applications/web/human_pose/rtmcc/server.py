#!/usr/bin/env python3
"""Local HTTP development server for the RTMCC MediaPipe WASM web demo.

Serves .wasm files with the required `application/wasm` MIME type and disables
aggressive caching so freshly rebuilt WASM/JS/pbtxt artifacts reload cleanly.

Usage:
    python3 applications/web/human_pose/rtmcc/server.py [port] [host]
"""

import http.server
import os
import sys


class WasmHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "application/javascript",
        ".mjs": "application/javascript",
        ".pbtxt": "text/plain; charset=utf-8",
        ".tflite": "application/octet-stream",
    }

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    host = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1"

    # Serve from repository root so /applications/web/human_pose/rtmcc/index.html works.
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
    os.chdir(repo_root)

    with ReusableThreadingHTTPServer((host, port), WasmHTTPRequestHandler) as httpd:
        url_host = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
        print(f"Serving repo root ({repo_root}) on http://{host}:{port}")
        print(f"Open: http://{url_host}:{port}/applications/web/human_pose/rtmcc/index.html")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server.")


if __name__ == "__main__":
    main()
