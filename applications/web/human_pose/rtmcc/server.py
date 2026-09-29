#!/usr/bin/env python3
"""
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


PORT      = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
BIND_ADDR = sys.argv[2]       if len(sys.argv) > 2 else '127.0.0.1'


SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__)) 
# Serve from the project root so /models is accessible
SERVE_DIR   = os.path.abspath(os.path.join(SCRIPT_DIR, '../../../../'))

class WasmHandler(http.server.SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler with WASM MIME type and COOP/COEP headers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=SERVE_DIR, **kwargs)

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
        if self.path == '/':
            self.send_response(302)
            self.send_header('Location', '/applications/web/human_pose/rtmcc/index.html')
            self.end_headers()
            return
        super().do_GET()

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        # Enable SharedArrayBuffer for WASM SIMD/Multi-threading
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        super().end_headers()

    def log_message(self, fmt, *args):
        # Colour-coded request log
        code   = args[1] if len(args) > 1 else ''
        color  = '\033[92m' if str(code).startswith('2') else (
                 '\033[93m' if str(code).startswith('3') else '\033[91m')
        reset  = '\033[0m'
        print(f'  {color}{code}{reset}  {args[0] if args else ""}')

if __name__ == '__main__':
    os.chdir(SERVE_DIR)

    print(f'  Serving:  {SERVE_DIR}')
    print(f'  App URL:  http://{BIND_ADDR}:{PORT}/applications/web/human_pose/rtmcc/index.html')
    print('  Open the App URL in Chrome or Firefox.')
    print()

    with http.server.ThreadingHTTPServer((BIND_ADDR, PORT), WasmHandler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print('\n  Server stopped.')
