#!/usr/bin/env bash
# scripts/build_web_wasm.sh
# ─────────────────────────
# Compiles web/wasm/keypoint_decoder.cpp into a WebAssembly module using
# Emscripten (em++).

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Default: $HOME/emsdk  — override with: EMSDK_DIR=/your/path make build-wasm
EMSDK_DIR="${EMSDK_DIR:-${HOME}/emsdk}"
SRC="${PROJECT_ROOT}/applications/web/wasm/keypoint_decoder.cpp"
OUT_DIR="${PROJECT_ROOT}/applications/web/wasm"


echo "   Source : ${SRC}"
echo "   Output : ${OUT_DIR}/keypoint_decoder.{js,wasm}"
echo ""

if command -v em++ &>/dev/null; then
  echo "   em++   : $(em++ --version | head -1)"
elif [[ -f "${EMSDK_DIR}/emsdk_env.sh" ]]; then
  echo "   Sourcing emsdk from ${EMSDK_DIR}…"
  source "${EMSDK_DIR}/emsdk_env.sh" >/dev/null
  echo "   em++   : $(em++ --version | head -1)"
else
  echo "  ERROR: em++ not found." >&2
  echo ""
  echo "  Install Emscripten:" >&2
  echo "    git clone https://github.com/emscripten-core/emsdk.git ~/emsdk" >&2
  echo "    cd ${EMSDK_DIR}" >&2
  echo "    ./emsdk install latest" >&2
  echo "    ./emsdk activate latest" >&2
  echo ""
  echo "  Then re-run this script (or set EMSDK_DIR)." >&2
  exit 1
fi

echo "  Compiling…"
em++ -O3 \
  -std=c++17 \
  \
  `# Module setup` \
  -s MODULARIZE=1 \
  -s EXPORT_NAME=createKeypointDecoder \
  \
  `# Exported C functions (must match extern "C" in keypoint_decoder.cpp)` \
  -s EXPORTED_FUNCTIONS='["_createHeatmapBuffer","_createParamsBuffer","_decodeKeypoints"]' \
  \
  `# Expose HEAPF32 so JS can read/write the WASM heap directly` \
  -s EXPORTED_RUNTIME_METHODS='["HEAPF32"]' \
  \
  `# Allow the WASM heap to grow at runtime (needed for large heatmap batches)` \
  -s ALLOW_MEMORY_GROWTH=1 \
  \
  `# Target a browser environment (no Node.js / file system APIs)` \
  -s ENVIRONMENT=web \
  \
  `# Embed the .wasm binary as a base64 blob inside the .js file.` \
  `# This makes deployment simple: a single .js file, no separate fetch.` \
  `# Remove this flag for a separate .wasm file (better caching for big modules).` \
  -s SINGLE_FILE=1 \
  \
  "${SRC}" \
  -o "${OUT_DIR}/keypoint_decoder.js"

echo ""
echo "  ✓ Build complete:"
echo "    ${OUT_DIR}/keypoint_decoder.js"
if [[ -f "${OUT_DIR}/keypoint_decoder.wasm" ]]; then
  echo "    ${OUT_DIR}/keypoint_decoder.wasm"
fi
echo ""
echo "  Serve the web app with:"
echo "    make run-web"
echo "  or:"
echo "    python3 web/server.py"
echo ""


