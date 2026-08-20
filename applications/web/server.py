#!/usr/bin/env python3
"""
DSAIL Pose Estimation — Web Server
===================================
Serves the web/ directory with the correct MIME types and HTTP headers
that browsers require to load WebAssembly modules and use the webcam.

Requirements
  • MIME type application/wasm  for .wasm files (browsers refuse to load
    wasm without the correct Content-Type).
  • COEP / COOP headers for cross-origin isolation (needed to use
    SharedArrayBuffer with some tfjs builds; harmless otherwise).
  • HTTPS is NOT required for localhost — getUserMedia works over plain
    HTTP on 127.0.0.1 / localhost.

Usage
  python3 applications/web/server.py              # serves at http://localhost:8080
  python3 applications/web/server.py 9090        # custom port
  python3 applications/web/server.py 8080 0.0.0.0  # listen on all interfaces (LAN)
"""

import http.server
import sys
import os

# ── Configuration ─────────────────────────────────────────────────────────────
PORT      = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
BIND_ADDR = sys.argv[2]       if len(sys.argv) > 2 else '127.0.0.1'

# Serve from the PROJECT ROOT (two levels up: applications/web/ → applications/ → root).
# This allows the browser to load:
#   /applications/web/index.html
#   /applications/web/wasm/keypoint_decoder.js
#   /models/weights/efficientnet_b0.tflite
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))  # applications/web/
APP_DIR     = os.path.dirname(SCRIPT_DIR)                  # applications/
SERVE_DIR   = os.path.dirname(APP_DIR)                     # project root

# ── Custom handler ────────────────────────────────────────────────────────────
class WasmHandler(http.server.SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler with WASM MIME type and COOP/COEP headers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=SERVE_DIR, **kwargs)

    # Override guess_type so .wasm files get the correct Content-Type.
    # Without this, Chromium and Firefox refuse to compile the WASM module.
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        '.wasm':    'application/wasm',
        '.js':      'application/javascript',
        '.mjs':     'application/javascript',
        '.json':    'application/json',
        '.tflite':  'application/octet-stream',
        '.html':    'text/html; charset=utf-8',
        '':         'application/octet-stream',
    }

    def do_GET(self):
        # Redirect bare root to the web app
        if self.path == '/':
            self.send_response(302)
            self.send_header('Location', '/applications/web/index.html')
            self.end_headers()
            return
        super().do_GET()

    def end_headers(self):
        # NOTE: We intentionally do NOT set Cross-Origin-Embedder-Policy here.
        # COEP requires all sub-resources (including CDN scripts) to send CORP
        # headers, which tfjs/jsDelivr CDN assets do not. Setting COEP would
        # block tfjs-tflite from loading its own WASM from the CDN.
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def log_message(self, fmt, *args):
        # Colour-coded request log
        code   = args[1] if len(args) > 1 else ''
        color  = '\033[92m' if str(code).startswith('2') else (
                 '\033[93m' if str(code).startswith('3') else '\033[91m')
        reset  = '\033[0m'
        print(f'  {color}{code}{reset}  {args[0] if args else ""}')


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    os.chdir(SERVE_DIR)

    print()
    print('  ╔══════════════════════════════════════════════════╗')
    print('  ║   DSAIL Pose Estimation — Web Server             ║')
    print('  ╠══════════════════════════════════════════════════╣')
    print(f'  ║   Serving:  {SERVE_DIR:<38}║')
    print(f'  ║   App URL:  http://{BIND_ADDR}:{PORT}/applications/web/index.html{"":<8}║')
    print('  ║                                                  ║')
    print('  ║   Open the App URL in Chrome or Firefox.         ║')
    print('  ║   Press Ctrl+C to stop.                          ║')
    print('  ╚══════════════════════════════════════════════════╝')
    print()

    with http.server.ThreadingHTTPServer((BIND_ADDR, PORT), WasmHandler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print('\n  Server stopped.')
